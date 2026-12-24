"""What a release before the kernel's own start on macOS writes about a live process and how it reads a row, by its code.

The function bodies are copied unchanged from ``e210776aa4a`` (``platform_layer``, ``platform_process_target``,
``process_custody``): the rows an update finds are made by this code, not by a hand-written sample, and the rows a
rollback leaves are read by it. ``python <this file> <pid>`` prints one custody fingerprint and one server binding of
``pid`` in the language and time zone of its own environment; with fingerprints as a JSON object after the PID it
prints which of them prove that process there. Never edited along with the product: it is the past.
"""

import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict

IS_WINDOWS = False
_windows_process_start_time = None  # the Windows arm is never reached here: that release already wrote a FILETIME
Path = pathlib.Path


def linux_process_stat(pid: int) -> tuple[int, list[bytes]]:
    """Start ticks (field 22) and the suffix from state onward, read from one Linux stat record."""
    pid = int(pid)
    path = Path("/proc") / str(pid) / "stat"
    head, separator, suffix = path.read_bytes().rpartition(b")")  # comm can contain ')'
    if not separator or not head.startswith(f"{pid} (".encode("ascii")):
        raise ValueError("invalid /proc stat header")
    fields = suffix.split()
    return int(fields[19]), fields


def proc_start_ticks(pid: int) -> int:
    """Boot-relative start time (``/proc/<pid>/stat`` field 22), or 0 when it cannot be read."""
    try:
        return linux_process_stat(pid)[0]
    except (OSError, ValueError, IndexError):
        return 0


_proc_start_ticks = proc_start_ticks
_BOOT_ID = ""


def _proc_boot_id() -> str:
    global _BOOT_ID
    if not _BOOT_ID:
        try:
            _BOOT_ID = pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip().replace("-", "")
        except (OSError, ValueError):
            pass  # A transient failure must not abort a custody sweep; retry next time.
    return _BOOT_ID


def process_start_time(pid: int) -> str:
    """Birth token: Linux boot-qualified ticks, ps wall clock on macOS/BSD or fallback, Windows FILETIME. Mint order,
    cross-boot limits and downgrade-compatible ledger fields: ARCHITECTURE §1 "Platform substrate"."""
    if pid <= 0:
        return ""
    if IS_WINDOWS:
        return _windows_process_start_time(pid)
    if not (ticks := _proc_start_ticks(pid)):
        return process_start_time_legacy(pid)  # no /proc here (macOS, BSD): ps is the only source
    if boot := _proc_boot_id():
        return f"{ticks}.{boot}"
    return legacy if (legacy := process_start_time_legacy(pid)) and legacy != str(ticks) else f"{ticks}."  # ps failed too


def process_start_time_legacy(pid: int) -> str:
    """Legacy ps wall-clock token (bare ticks as last resort); Windows FILETIME.

    Used for downgrade-safe ledger writes and _legacy_start_matches comparison."""
    if pid <= 0:
        return ""
    if IS_WINDOWS:
        return _windows_process_start_time(pid)
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=5)
        text = (out.stdout or "").strip()
        if out.returncode == 0 and text:
            return text
    except Exception:
        pass
    ticks = _proc_start_ticks(pid)
    return str(ticks) if ticks else ""


def process_command(pid: int) -> str:
    """Return the live command line, canonically quoting native Windows argv."""
    if IS_WINDOWS:
        try:
            import psutil

            return subprocess.list2cmdline(psutil.Process(int(pid)).cmdline())
        except Exception:
            return ""
    try:
        # BSD ps needs -ww to retain long packaged interpreter/script argv.
        result = subprocess.run(["ps", "-ww", "-p", str(int(pid)), "-o", "command="],
                                capture_output=True, text=True, timeout=3)
        return result.stdout.strip()
    except Exception:
        return ""


def _cmd_sha256(cmd: Any) -> str:
    try:
        if isinstance(cmd, (list, tuple)):
            text = "\0".join(str(part) for part in cmd)
        else:
            text = str(cmd or "")
        return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
    except Exception:
        return ""


def _live_cmd_sha256(pid: int) -> str:
    command = process_command(pid)
    if not command:
        return ""
    return hashlib.sha256(command.encode("utf-8", errors="replace")).hexdigest()


def process_fingerprint(pid: int, cmd: Any = None) -> Dict[str, str]:
    """The measured birth/command identity of a live PID, as custody rows record it."""
    return {
        # DOWNGRADE-SAFE split: the unversioned field keeps the legacy ``ps``
        # spelling an N-1 reader still understands (a rollback that reads a
        # boot-qualified token here would mismatch every row and prune it
        # WITHOUT killing, orphaning the process forever), while the current
        # reader prefers the boot-qualified sibling below. One extra ``ps``
        # per SPAWN (the write path always paid it before /proc-first); the
        # hot sweep path stays subprocess-free.
        "start_time": (legacy_start := process_start_time_legacy(pid)),
        **(
            {"start_time_boot": boot_start}
            if (boot_start := process_start_time(pid)) and boot_start != legacy_start
            else {}
        ),
        # The LIVE command line (what the OS reports) is the reap-time
        # comparison anchor; the argv we passed may differ cosmetically.
        "cmd_sha256": _live_cmd_sha256(pid) or _cmd_sha256(cmd),
    }


def pid_is_alive(pid: int) -> bool:  # the process asked about is the caller's own living child: not in question here
    return True


def pid_is_zombie(pid: int) -> bool:
    return False


def _legacy_start_matches(pid: int, recorded: str, current: str) -> bool:
    """Compare a recorded LEGACY spelling against a live boot-qualified token.

    Runs solely AFTER the direct equalities already failed, so the one extra ``ps``
    stays off the reaper's hot path and a genuinely different process still fails
    every form. ``recorded`` is the ``ps -o lstart=`` field (the spelling the ledger
    keeps writing for downgrade safety) or, from the one host class with no usable
    ``ps``, a bare tick count — which ``process_start_time_legacy`` reproduces there,
    so that shape resolves too. What this helper deliberately does NOT do is treat a
    bare tick as the tick-half of a boot-qualified live token: ticks recur across
    reboots, and a token carrying no boot id must never authorize a kill (a mismatch
    prunes; it does not kill).

    Residual, stated rather than hidden: the ``"<ticks>."`` separator form, minted
    only when the boot id AND ``ps`` both fail, string-matches its cross-boot twin on
    the direct equality BEFORE this helper is consulted. That is why the separator
    form is the mint order's last resort rather than the boot-id-less default.
    """
    ticks, sep, _ = current.partition(".")
    if not (sep and ticks.isdigit()):
        # The current token IS the legacy ``ps`` form (no /proc, or the boot id was
        # unreadable so ``ps`` won the mint order): re-running ``ps`` would return the
        # byte-identical value that already failed the equality above, and a bare-tick
        # row deliberately does NOT resolve here — see below.
        return False
    # A token carrying NO boot id must never authorize a kill: boot-relative ticks
    # recur across reboots, and a recycled pid + the same command hash is exactly the
    # cross-boot collision this change exists to refuse. The one host class that ever
    # MINTS bare ticks (no usable ``ps``) still resolves through
    # ``process_start_time_legacy``, whose own fallback IS ``str(ticks)`` there; on a
    # ``ps``-capable host a bare-tick row compares against the ``ps`` spelling, fails,
    # and is PRUNED — the safe direction (prune, never kill).
    return bool(recorded) and process_start_time_legacy(pid) == recorded


def _fingerprint_matches(entry: Dict[str, Any], *, require_measured: bool = False) -> bool:
    """STRICT identity: the live process must still BE the recorded one.

    pid alive + same start_time (when we have one) + same command hash (when
    we have one). A recycled pid fails this and is left alone. We never match
    by command-line class. The start-time comparison is DUAL-FORMAT on Linux:
    the cheap current representation first, and the pre-upgrade spelling only
    once that mismatched (see ``_legacy_start_matches``). Explicit stop sets
    ``require_measured``: both recorded dimensions must match these exact live
    observations; retention alone may tolerate unavailable measurements.
    """
    pid = int(entry.get("pid") or 0)
    if pid <= 0 or not pid_is_alive(pid) or pid_is_zombie(pid):
        return False
    fp = entry.get("fingerprint") if isinstance(entry.get("fingerprint"), dict) else {}
    recorded_boot = str(fp.get("start_time_boot") or "")
    recorded_start = str(fp.get("start_time") or "")
    recorded_cmd = str(fp.get("cmd_sha256") or "")
    if require_measured and not ((recorded_boot or recorded_start) and recorded_cmd):
        return False
    if IS_WINDOWS and not (recorded_boot or recorded_start):
        # Before native Windows observations this hash came from submitted argv,
        # not the live command spelling. Keep its old liveness-only retention;
        # it never supplies the measured identity required to signal a process.
        return not require_measured
    if recorded_boot or recorded_start:
        live_start = process_start_time(pid)
        if require_measured and not live_start:
            return False
        if live_start and not (
            # Preferred: the exact boot-qualified token of a row written by THIS line.
            (recorded_boot and live_start == recorded_boot)
            # Same-form equality (macOS/BSD ``ps`` rows, and every pre-upgrade row
            # whose spelling the live mint still produces).
            or live_start == recorded_start
            # Compatibility spellings: a boot-qualified live token against the
            # legacy ``ps`` field (boot id became readable mid-generation, or a
            # pre-upgrade row) — one ``ps``, only on this already-mismatched path,
            # and ONLY for rows carrying no boot sibling: a mismatched recorded
            # boot token is POSITIVE evidence of another boot, and on a ``ps``-less
            # host the legacy helper degrades to bare ticks, which would let a
            # cross-boot recycled pid resolve through the fallback. Refuted boot
            # evidence prunes; it never re-qualifies through a weaker spelling.
            or (not recorded_boot and _legacy_start_matches(pid, recorded_start, live_start))
        ):
            return False
    if recorded_cmd:
        live_cmd = _live_cmd_sha256(pid)
        if require_measured and not live_cmd:
            return False
        if live_cmd and live_cmd != recorded_cmd:
            return False
        if not live_cmd and not recorded_start:
            # Windows: no command line and no start time — liveness is all we
            # have (same degradation as workspace_executor records).
            return True
    return True


def _binding(pid: int) -> Dict[str, Any]:  # the POSIX arm of ``server_process.record_service_binding``
    return {"source": "process_start_time", "start_time": process_start_time(pid), "cmd_sha256": _live_cmd_sha256(pid)}


if __name__ == "__main__":
    asked = int(sys.argv[1])
    if len(sys.argv) > 2:
        print(json.dumps({key: _fingerprint_matches({"pid": asked, "fingerprint": row}, require_measured=True)
                          for key, row in json.loads(sys.argv[2]).items()}))
    else:
        print(json.dumps({"row": process_fingerprint(asked), "binding": _binding(asked)}))
