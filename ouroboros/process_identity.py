"""Validated kernel-derived birth identity: the one parser death proof compares.

A living process keeps one birth from fork to exit, across exec, so two
validated tokens of ONE kind that differ prove that the process now at a pid is
not the recorded one. Equal tokens, two kinds, and any unvalidated spelling
prove nothing. Validated kinds:

- ``darwin-start:<sec>.<usec6>``: macOS ``p_starttime`` from
  ``platform_darwin_abi.kernel_birth``; the same bytes whatever the reader's
  timezone or locale. A wall-clock instant, so equality only, never order;
- ``win-filetime:<int>``: Windows creation FILETIME (UTC);
- ``<ticks>.<32-hex boot_id>`` and ``<ticks>``/``<ticks>.``: Linux start ticks,
  boot-qualified or boot-relative.

``ps -o lstart=`` text renders the start in the asker's timezone and locale, so
two readings of one living process can differ: it is never a kind. Every release
before ``platform_layer.process_start_time`` minted the kernel's own start on macOS
recorded that text there; whoever meets such a record answers "cannot tell" unless
other evidence settles it (``process_custody._recorded_identity``). Worker
ready/quiescent rows and review controller identities carry ``kernel_birth`` beside
the older field; their comparators let ``same_birth`` decide first.
"""

from __future__ import annotations

import os
import re

from ouroboros import platform_darwin_abi


def birth_identity(token: str) -> tuple | None:
    """The identity a validated birth token spells, or None for anything else."""
    if not isinstance(token, str):
        return None
    if match := re.fullmatch(r"darwin-start:([0-9]+)\.([0-9]{6})", token):
        return ("darwin", int(match.group(1)), int(match.group(2)))
    if match := re.fullmatch(r"win-filetime:([0-9]+)", token):
        return ("windows", int(match.group(1)))
    if match := re.fullmatch(r"([0-9]+)\.([0-9a-f]{32})", token):
        return ("linux_boot", int(match.group(1)), match.group(2))
    if match := re.fullmatch(r"([0-9]+)\.?", token):
        return ("ticks", int(match.group(1)))
    return None


def same_birth(first: str | None, second: str | None) -> bool | None:
    """True or False only for two validated identities of one kind; None proves nothing.

    True names one process, never one program image: the birth survives exec.
    """
    first_id, second_id = birth_identity(first), birth_identity(second)
    if not (first_id and second_id and first_id[0] == second_id[0]):
        return None
    return first_id == second_id


def different_birth(live: str, recorded: str) -> bool:
    """Positive only when both identities are validated, of one kind, and unequal."""
    return same_birth(live, recorded) is False


def process_kernel_birth(pid: int) -> str | None:
    """``pid``'s validated birth token, or None when it cannot be read or validated.

    macOS reads the kernel record only (no ``ps`` fallback); elsewhere the
    existing ``process_start_time`` token counts only when it parses as a kind.
    """
    if platform_darwin_abi.IS_DARWIN:
        return platform_darwin_abi.start_token(pid) or None
    from ouroboros.platform_layer import process_start_time

    try:
        token = process_start_time(pid)
    except Exception:
        return None  # unknown evidence holds; it must never abort a custody sweep
    return token if birth_identity(token) else None


_OWN = (0, "")  # this process's number and birth, once the system has answered


def own_kernel_birth() -> str:
    """This process's own birth, "" while the system does not tell it. It never changes, so an answer is kept (a fork
    asks for its own): on Windows every lock stamps it."""
    global _OWN
    own, pid = _OWN, os.getpid()
    if own[0] != pid and (born := process_kernel_birth(pid)):
        own = _OWN = (pid, born)
    return own[1] if own[0] == pid else ""


def process_zombie(pid: int) -> bool | None:
    """Whether ``pid`` is an exited, unreaped process, from the one macOS kernel read; None elsewhere
    or when unreadable (the caller then asks its platform's own probe)."""
    if platform_darwin_abi.IS_DARWIN:
        record = platform_darwin_abi.kernel_birth(pid)
        return record[2] if record else None
    return None


def observe_process(pid: int) -> tuple[str | None, bool | None]:
    """An addressed, validated birth token and whether that process can still run.

    No process-table scan or ps fallback. A hidden procfs record alone cannot establish absence.
    Read the thread count with its state: a zombie leader can have live threads.
    """
    from ouroboros import platform_layer as pl

    if type(pid) is not int or not 0 < pid < (2**32 if pl.IS_WINDOWS else 2**31):
        return None, None
    if pl.IS_WINDOWS:
        return pl.windows_process_observation(pid)
    if pl.pid_provably_gone(pid):
        return None, False
    if platform_darwin_abi.IS_DARWIN:
        if record := platform_darwin_abi.kernel_birth(pid):
            return f"darwin-start:{record[0]}.{record[1]:06d}", not record[2]
    elif pl.IS_LINUX:
        from ouroboros.process_containment import _stat_fields_live

        try:
            ticks, fields = pl.linux_process_stat(pid)
            if ticks > 0 and len(fields[0]) == 1 and int(fields[17]) > 0:
                token = f"{ticks}.{pl._proc_boot_id()}"
                if birth_identity(token):
                    return token, _stat_fields_live(fields)
        except (OSError, ValueError, IndexError):
            return None, None
    return None, None
