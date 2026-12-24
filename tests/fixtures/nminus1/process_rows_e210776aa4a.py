"""What a release before the kernel's own start on macOS writes about a live process, as its code wrote it.

The function bodies are copied unchanged from ``e210776aa4a`` (``platform_layer``, ``platform_process_target``,
``process_custody``): the rows an update finds are made by this code, not by a hand-written sample. Run as a program,
``python <this file> <pid>`` prints one custody fingerprint and one server binding of ``pid`` in the language and time
zone of its own environment. Never edited along with the product: it is the past.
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


def _binding(pid: int) -> Dict[str, Any]:  # the POSIX arm of ``server_process.record_service_binding``
    return {"source": "process_start_time", "start_time": process_start_time(pid), "cmd_sha256": _live_cmd_sha256(pid)}


if __name__ == "__main__":
    print(json.dumps({"row": process_fingerprint(int(sys.argv[1])), "binding": _binding(int(sys.argv[1]))}))
