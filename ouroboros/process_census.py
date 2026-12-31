"""Kernel-state readers for work scopes: the marker grammar, one census, typed identities.

Every process that exists because of work has one custodian that can see it and end it
by measured identity (DEVELOPMENT "Process Custody Rule"). What that custodian reads here
is live kernel state, never what a command line looks like:

* the scope MARKER, an environment entry ``NAME=1`` whose name carries a random 128-bit
  hex id (``OURO_INSTALL_SCOPE_<hex>`` for the installation, ``OURO_TASK_SCOPE_<hex>`` for
  a task; the engine's ``CLAUDEXOR_RUN_SCOPE_<hex>`` is recognised for shedding and read
  from the engine's own index at Panic). Inherited by descendants; Linux reads exact
  NUL-separated ``/proc/<pid>/environ`` entries, but nondumpable/setuid peers may hide them;
  ``OURO_LAUNCH_SCOPE_<hex>`` names one service launch, whose own stop alone reads it;
  on macOS only for non-platform binaries — ``ps -E`` shows no environment for Apple's
  own ``/bin/sh``, ``/bin/sleep``, ``/usr/bin/find`` under SIP, so the marker alone is
  blind to exactly a ``find`` orphaned under a killed shell. ``ps -E`` also prints that
  environment after the argv in ONE text column, matched word by word: a process whose
  argv (or another variable's value) holds the exact word ``NAME=1`` reads as a member
  and is signalled with the scope. Only the random 128-bit name keeps a stranger out —
  practically, not structurally (a disclosed residual);
* each process's pid, ppid, pgid, state and BIRTH: the C-locale ``ps -o lstart`` text,
  spelled from a fixed English table so a Linux ``/proc`` birth compares equal to the
  engine's recorded text whatever the server's locale — the identity a recorded group or
  descendant is re-measured against before any signal. Births compare in ONE spelling,
  ``canonical_birth`` (whitespace collapsed): ``ps``/``ctime`` pad a one-digit day
  (``Oct  1``), the engine's index writes ``Oct 1``, old records keep either. And in ONE
  zone, the one a ``ps`` without ``TZ`` prints (``_birth_zone``): this server's own ``TZ``
  never respells a birth, and a zone it cannot read leaves births unreadable. Residuals, a
  zone-less text's: a system zone change between record and check respells every recorded
  birth, so a live recorded process reads as another one (a zone-free birth needs the
  engine's schema); a DST fall-back hour spells two instants alike; Linux ``btime`` moves
  with clock steps; records written under another effective ``TZ`` read as other processes
  (no migration: the feature is unpublished); the engine's own floors parse in its daemon's ``TZ``.

Every answer about one process is typed: ``alive`` or ``zombie`` with birth and pgid,
``absent`` (ESRCH) or ``unreadable`` (a failed or stalled reader, or a Linux ``/proc`` row
with no readable kernel boot time or zone to spell its birth in); unreadable is never read
as gone. Linux reads ``/proc`` (the documented Docker image ships no ``ps``); macOS reads
ONE ``ps -A`` for the table (``-E`` only when a marker is asked for) and ONE ``ps -p a,b,c``
per identity batch, both under the C locale without ``TZ`` and with every scope marker shed,
so the reader never lists itself. Environment bytes
are never logged or persisted. Windows has no environment census. Membership, the reap and
the durable records live in ``process_scope``.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
import secrets
import subprocess
import time
import zoneinfo
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import platform_layer as _pl
from ouroboros.process_identity import birth_identity, same_birth

SCOPE_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*_SCOPE_[0-9a-f]{32}$")
# A minted marker as a Windows environment reads it back: ``os.environ`` there upper-cases every name a process sets or
# inherits, so the whole name comes back upper-cased, there and only there. Mixed-case hex is never a marker.
_WINDOWS_ENV_SCOPE_KEY_RE = re.compile(r"[A-Z][A-Z0-9_]*_SCOPE_[0-9A-F]{32}")
SCOPE_VALUE = "1"
INSTALL_SCOPE_PREFIX = "OURO_INSTALL_SCOPE_"
TASK_SCOPE_PREFIX = "OURO_TASK_SCOPE_"
LAUNCH_SCOPE_PREFIX = "OURO_LAUNCH_SCOPE_"  # one service launch's own: its stop's reach, never a task lifetime
RUN_SCOPE_PREFIX = "CLAUDEXOR_RUN_SCOPE_"

_CENSUS_TIMEOUT_SEC = 20
_BIRTH_TIMEOUT_SEC = 5

# Typed per-member answers.
IDENTITY_ALIVE = "alive"
IDENTITY_ZOMBIE = "zombie"
IDENTITY_ABSENT = "absent"
IDENTITY_UNREADABLE = "unreadable"


# --------------------------------------------------------------------------- markers

def mint_marker(prefix: str) -> str:
    """A fresh grammar-shaped scope name: ``<PREFIX><32 random hex digits>``."""
    name = f"{prefix}{secrets.token_hex(16)}"
    if not SCOPE_NAME_RE.match(name):
        raise ValueError(f"scope prefix {prefix!r} does not fit the marker grammar")
    return name


def is_scope_name(name: str) -> bool:
    return bool(SCOPE_NAME_RE.match(str(name or "")))


def is_launch_marker(name: str) -> bool:
    """One service launch's own marker, never a task's or the installation's."""
    return is_scope_name(name) and str(name).startswith(LAUNCH_SCOPE_PREFIX)


def launch_id(marker: str) -> str:
    """The launch owner's nonce as its id: never a name, pid or time-derived substitute."""
    return f"launch-{marker[len(LAUNCH_SCOPE_PREFIX):]}" if is_launch_marker(marker) else ""


def env_scope_name(key: str) -> str:
    """The minted marker an environment key names; ``""`` for any other key. Everywhere that is the minted spelling,
    whole (no trailing byte); on Windows, whose environment keeps names upper-cased, also the whole name upper-cased.
    POSIX keeps names as set, so an upper-cased look-alike there is an ordinary variable, as it always was."""
    key = str(key or "")
    if SCOPE_NAME_RE.fullmatch(key):
        return key
    if _pl.IS_WINDOWS and _WINDOWS_ENV_SCOPE_KEY_RE.fullmatch(key):
        return key[:-32] + key[-32:].lower()
    return ""


def scope_entries(env: Mapping[str, str], *, prefix: str = "") -> Dict[str, str]:
    """The grammar-shaped ``NAME=1`` entries of ``env`` (optionally one role's), each under its minted name."""
    return {name: SCOPE_VALUE for key, value in env.items()
            if (name := env_scope_name(key)) and str(value) == SCOPE_VALUE and name.startswith(prefix)}


def shed_scopes(env: Mapping[str, str], *, keep_prefixes: Iterable[str] = (INSTALL_SCOPE_PREFIX,)) -> Dict[str, str]:
    """``env`` without the scope markers a longer-lived custodian must not inherit.

    The managed daemon and a keep/session service keep the installation marker and
    drop task and engine-run markers: inheriting one would end them with the first
    task or run that happened to start them. A marker is recognised as ``env_scope_name``
    reads it and a kept one goes on under its minted name; where a mapping holds both
    spellings of one marker, the minted key's value is the one kept, whatever their order.
    """
    kept = tuple(keep_prefixes)
    out: Dict[str, str] = {}
    for key, value in env.items():
        name = env_scope_name(key)
        if not name:
            out[key] = value
        elif kept and name.startswith(kept):
            if key == name or name not in out:
                out[name] = value
    return out


def installation_scope_entries(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The installation marker entries present in ``env`` (default: this process)."""
    return scope_entries(os.environ if env is None else env, prefix=INSTALL_SCOPE_PREFIX)

# --------------------------------------------------------------------------- identity and census

def canonical_birth(text: object) -> str:
    """The one comparable spelling of a birth: whitespace runs collapsed, as the engine's
    index writes it. Both spellings of a one-digit day name one instant; every typed answer
    (``_Row``, ``_Identity``) carries this form, and a recorded birth is compared,
    de-duplicated and saved anew in it (an old record keeps its bytes until a pass rewrites it)."""
    return " ".join(str(text or "").split())


@dataclass
class _Row:
    pid: int
    ppid: int
    pgid: int
    birth: str          # the C-locale ``ps -o lstart`` text, canonical, compared for equality
    epoch: float        # the same instant as seconds, for "born after the recorded leader"
    state: str = IDENTITY_ALIVE
    markers: Optional[set] = field(default_factory=set)  # None: environment unreadable
    linux_birth: str = ""  # start ticks from the same stat as ppid and pgid, plus the boot ID when readable

    def __post_init__(self) -> None:
        self.birth = canonical_birth(self.birth)


@dataclass
class _Identity:
    state: str          # alive | zombie | absent | unreadable
    birth: str = ""     # canonical, like ``_Row.birth``
    pgid: int = 0
    ppid: int = 0
    linux_birth: str = ""

    def __post_init__(self) -> None:
        self.birth = canonical_birth(self.birth)


# The C-locale spelling ``ps -o lstart`` and procps's ``ctime`` print: fixed tables, so the
# server's own LC_TIME can never change how a birth is spelled or compared.
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTHS = {name: index for index, name in enumerate(_MONTH_NAMES, start=1)}
_LSTART = r"[A-Za-z]{3} [A-Za-z]{3} +\d{1,2} \d\d:\d\d:\d\d \d{4}"
_LSTART_RE = re.compile(r"^[A-Za-z]{3} ([A-Za-z]{3}) +(\d{1,2}) (\d\d):(\d\d):(\d\d) (\d{4})$")
_CENSUS_ROW_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(" + _LSTART + r")\s+(\S+)\s*(.*)$")
_IDENTITY_ROW_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(" + _LSTART + r")\s+(\S+)\s*$")


def _ps_env() -> Dict[str, str]:
    # English month/day names whatever the server's locale (the parser has no locale
    # tables); no ``TZ``, like the engine's own ps env, so both spell a birth in the one OS
    # zone (``_birth_zone``); the census's own ps child carries NO scope marker, so it never lists itself.
    env = {key: value for key, value in os.environ.items() if key != "TZ"}
    return shed_scopes({**env, "LC_ALL": "C", "LANG": "C"}, keep_prefixes=())


_BIRTH_ZONE: List[Any] = []


def _birth_zone() -> Any:
    """The zone a birth is spelled and parsed in: the one a ``ps`` without ``TZ`` prints (the
    engine's; ours sheds it, ``_ps_env``). With no ``TZ`` key in this server's environment that
    is libc local time (``None``); with one, empty included, the OS zone read from
    ``/etc/localtime``, cached once proven. ``False`` while that cannot be read: no birth is
    spelled or parsed then, never a guessed UTC, local or zero instant (a failure is retried)."""
    if "TZ" not in os.environ:
        return None
    if not _BIRTH_ZONE:
        try:
            with open("/etc/localtime", "rb") as handle:
                _BIRTH_ZONE.append(zoneinfo.ZoneInfo.from_file(handle, key="localtime"))
        except Exception:
            return False
    return _BIRTH_ZONE[0]


def birth_epoch(text: str) -> float:
    """Seconds since the epoch for one ``lstart`` text in the birth zone; 0.0 when it does not
    parse or the zone is unreadable (a floor recorded but unreadable is never replaced by a
    weaker one: ``process_scope.scope_members``)."""
    match = _LSTART_RE.match(canonical_birth(text))
    zone = _birth_zone() if match else False
    if zone is False:
        return 0.0
    month, day, hour, minute, second, year = match.groups()
    try:
        return _dt.datetime(int(year), _MONTHS[month], int(day), int(hour), int(minute), int(second),
                            tzinfo=zone).timestamp()
    except (KeyError, ValueError, OverflowError):
        return 0.0


def lstart_text(epoch: float) -> str:
    """The C-locale ``ps -o lstart`` spelling of ``epoch`` (procps prints ``ctime`` of
    ``btime + starttime // CLK_TCK``) from the fixed English tables, so a Linux birth read
    from ``/proc`` compares equal (``canonical_birth``) to the engine's recorded text under
    any LC_TIME, in the birth zone; ``""`` while that zone is unreadable (``_birth_zone``)."""
    zone = _birth_zone()
    if zone is False:
        return ""
    when = time.localtime(int(epoch)) if zone is None else _dt.datetime.fromtimestamp(int(epoch), zone).timetuple()
    return (f"{_WEEKDAYS[when.tm_wday]} {_MONTH_NAMES[when.tm_mon - 1]} {when.tm_mday:>2} "
            f"{when.tm_hour:02}:{when.tm_min:02}:{when.tm_sec:02} {when.tm_year}")


def _state_letter(text: str) -> str:
    return IDENTITY_ZOMBIE if str(text or "").startswith("Z") else IDENTITY_ALIVE


# --- Linux: /proc needs no ps (the documented Docker image ships none)

_BOOT_EPOCH: List[float] = []


def _boot_epoch() -> Optional[float]:
    """The kernel's ``btime`` from ``/proc/stat``, cached once read. ``None`` when the file is
    unreadable or holds no positive integer ``btime``: never a zero that would spell a live
    process's birth as 1970 and read it as another process. A failure is not cached."""
    if not _BOOT_EPOCH:
        try:
            with open("/proc/stat", "rb") as handle:
                for line in handle:
                    if line.startswith(b"btime "):
                        if (boot := int(line.split()[1])) > 0:
                            _BOOT_EPOCH.append(float(boot))
                        break
        except (OSError, ValueError, IndexError):
            pass
    return _BOOT_EPOCH[0] if _BOOT_EPOCH else None


def parse_proc_stat(data: bytes, *, boot_epoch: float, hz: int) -> Tuple[str, int, int, float]:
    """``(state, ppid, pgid, birth_epoch)`` from one ``/proc/<pid>/stat`` body (comm is
    parenthesised and may hold spaces or ``)``, so fields follow the LAST ``)``)."""
    return _stat_birth(data, boot_epoch, hz)[:4]


def _stat_birth(data, boot_epoch, hz):
    fields = data.rpartition(b")")[2].split()
    state = fields[0].decode("ascii", "replace")
    ppid, pgid, start_ticks = int(fields[1]), int(fields[2]), int(fields[19])
    return state, ppid, pgid, float(int(boot_epoch) + start_ticks // max(1, int(hz))), start_ticks


def _token(ticks, boot):
    # Losing the boot ID must never erase the subsecond part of the measurement.
    return f"{ticks}.{boot or ''}"


def _proc_identity(pid: int) -> _Identity:
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as handle:
            data = handle.read()
    except FileNotFoundError:
        return _Identity(IDENTITY_ABSENT)
    except ProcessLookupError:
        return _Identity(IDENTITY_ABSENT)
    except OSError:
        return _Identity(IDENTITY_UNREADABLE)
    boot = _boot_epoch()
    if boot is None:
        return _Identity(IDENTITY_UNREADABLE)  # present, but no birth can be spelled: never a guessed one
    try:
        state, ppid, pgid, epoch, ticks = _stat_birth(data, boot, os.sysconf("SC_CLK_TCK"))
    except (ValueError, IndexError, OSError):
        return _Identity(IDENTITY_UNREADABLE)
    birth = lstart_text(epoch)
    if not birth:
        return _Identity(IDENTITY_UNREADABLE)
    return _Identity(_state_letter(state), birth, pgid, ppid, _token(ticks, _pl._proc_boot_id()))


def _proc_rows(assignments: set, wanted: set) -> Optional[Dict[int, _Row]]:
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    boot = _boot_epoch()
    if boot is None or _birth_zone() is False:
        return None  # no boot time or zone, no comparable birth: the table is unknown, never guessed
    hz = os.sysconf("SC_CLK_TCK")
    boot_id = _pl._proc_boot_id()
    rows: Dict[int, _Row] = {}
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/stat", "rb") as handle:
                state, ppid, pgid, epoch, ticks = _stat_birth(handle.read(), boot, hz)
        except (OSError, ValueError, IndexError):
            continue  # gone between listdir and read, or unreadable: not a row we can name
        rows[pid] = _Row(pid, ppid, pgid, lstart_text(epoch), epoch, _state_letter(state),
                         _proc_markers(pid, assignments, wanted), _token(ticks, boot_id))
    return rows or None


def _proc_markers(pid: int, assignments: set, wanted: set) -> Optional[set]:
    if not assignments:
        return set()
    try:
        with open(f"/proc/{pid}/environ", "rb") as handle:
            entries = set(handle.read().split(b"\0"))
    except OSError:
        return None  # gone, nondumpable or another user's: unknown, not "no"
    present = {entry.decode("utf-8", "replace") for entry in entries}
    return {marker for marker in wanted if f"{marker}={SCOPE_VALUE}" in present}


def shows_marker(pid: int, markers: Iterable[str]) -> bool:
    """Does whoever has ``pid`` show one of ``markers`` now (Linux, one addressed environment read)? Unreadable is no."""
    wanted = set(markers)
    return bool(_proc_markers(int(pid), wanted, wanted))


def launch_token(entry: Mapping[str, Any]) -> dict:
    """Import only boot-qualified launch evidence. Never sample a launch again."""
    if _pl.IS_LINUX:
        fingerprint = entry.get("fingerprint")
        if not isinstance(fingerprint, Mapping):
            fingerprint = {}
        for token in (entry.get("linux_birth"), entry.get("kernel_birth"),
                      fingerprint.get("start_time_boot"), fingerprint.get("start_time")):
            if (parsed := birth_identity(token)) and parsed[0] == "linux_boot":
                return {"linux_birth": token}
    return {}


def member_key(item: Mapping[str, Any]) -> tuple:
    """The pid and lstart alone can describe two different members of one stop."""
    token = item.get("linux_birth")
    return int(item.get("pid") or 0), canonical_birth(item.get("birth")), token if isinstance(token, str) else ""


def leader_member(group: Mapping[str, Any]) -> dict:
    return {"pid": int(group.get("pgid") or 0), "birth": canonical_birth(group.get("leader_birth")),
            **{key: group[key] for key in ("target", "linux_birth") if key in group}, **launch_token(group)}


def member_matches(item: Mapping[str, Any], row) -> Optional[bool]:
    """None when the recorded ticks cannot be compared. Empty ticks require independent proof at delivery."""
    if row.birth != canonical_birth(item.get("birth")):
        return False
    if _pl.IS_LINUX and "linux_birth" in item and item["linux_birth"] != "":
        # A later read may add a boot ID. Compare all the evidence originally
        # measured, never discard an ID that was present at the first read.
        match = same_birth(item["linux_birth"], row.linux_birth)
        if match is None:
            recorded, live = birth_identity(item["linux_birth"]), birth_identity(row.linux_birth)
            if recorded and recorded[0] == "ticks" and live and live[0] == "linux_boot":
                return recorded[1] == live[1]
        return match
    return True


def _recorded_sources(items, groups):
    return [(item, item) for item in items] + [(group, leader_member(group)) for group in groups]


def pin_members(items, groups, members=None, refuted=()):
    """Use the strongest recorded birth for each target before looking at a live number.

    On discovery pin legacy copies once, so a rescan cannot adopt a replacement.
    An absent or different first occupant leaves no ticks to pin. Block rebinding
    that source with None, which cannot compare equal to any kernel birth.
    An explicit empty field still requires a live link. Never qualify a new marker
    sighting from an older record.
    """
    if not _pl.IS_LINUX:
        return
    records = _recorded_sources(items, groups)
    tokens = {}
    for item, identity in records:
        pid, birth, _ = member_key(identity)
        item.update(launch_token(item))
        token = item.get("linux_birth")
        if (parsed := birth_identity(token)) and parsed[0] in ("linux_boot", "ticks"):
            tokens.setdefault((pid, birth, item.get("target")), set()).add(token)
    for item, identity in records:
        if "linux_birth" in item:
            continue
        pid, birth, _ = member_key(identity)
        prior = tokens.get((pid, birth, item.get("target")))
        if prior:
            item["linux_birth"] = next(iter(prior)) if len(prior) == 1 else None
        elif (pid, birth) in refuted:
            item["linux_birth"] = None
        elif members and (row := members.get(pid)) and row.linux_birth and birth == row.birth:
            item["linux_birth"] = row.linux_birth


class LinuxBindings:
    """Restrict repeat readings of coarse captures and group leaders to the first birth.

    Track the copies pin_members updates, including those later discharged. These
    restrictions never enlist a process. A missing result leaves weak sources
    unverified, while a completed pass can leave unseen sources for discovery.
    """

    def __init__(self, saved):
        self.interrupted = saved is None
        self.sources = {member_key(item)[:2]: item for item in saved or ()}

    def track(self, items, groups):
        if not _pl.IS_LINUX:
            return
        for item, identity in _recorded_sources(items, groups):
            key = member_key(identity)[:2]
            if key[0] <= 1 or not key[1] or "markers" in item:
                continue
            if "linux_birth" in identity:
                # An interrupted source persists as an empty token in known_members.
                # Keep it unverified without imposing its link requirement on a new mark.
                if identity["linux_birth"] == "" and (
                        self.interrupted or self.sources.get(key, {}).get("linux_birth", "") is None):
                    item["linux_birth"] = None
                    self.sources.setdefault(key, item)
                continue
            prior = self.sources.setdefault(key, item)
            if self.interrupted or "linux_birth" in prior:
                item["linux_birth"] = prior.get("linux_birth")

    def records(self):
        return [{"pid": pid, "birth": birth, "linux_birth": item["linux_birth"]}
                for (pid, birth), item in self.sources.items() if "linux_birth" in item]


def readable_members(members, *, bindings=False):
    """Reject damaged Panic evidence before filtering or indexing can lose a restriction."""
    if not isinstance(members, list):
        return False
    seen = set()
    for item in members:
        if not (isinstance(item, dict) and type(item.get("pid")) is int and item["pid"] > 1
                and isinstance(item.get("birth"), str) and item["birth"].strip()):
            return False
        if bindings:
            key = member_key(item)[:2]
            if "linux_birth" not in item or key in seen:
                return False
            if item["linux_birth"] is not None:
                parsed = birth_identity(item["linux_birth"])
                if not parsed or parsed[0] not in ("linux_boot", "ticks"):
                    return False
            seen.add(key)
        elif not isinstance(item.get("linux_birth", ""), str) or not (
                isinstance(item.get("markers", []), list)
                and all(isinstance(name, str) and is_scope_name(name) for name in item.get("markers", []))):
            return False
    return True


def separate_proof(outcome, held_reason, origins, per_target):
    """Only the public history combines different births on one PID. Keep retry evidence private."""
    by_pid = {}
    for (pid, _, _), targets in origins.items():
        by_pid.setdefault(pid, set()).update(targets)
    if by_pid:
        outcome["origins"] = {pid: sorted(targets, key=str) for pid, targets in by_pid.items()}
    known = []
    for bucket in ("survivors", "unverified"):
        for item in outcome[bucket]:
            targets = (origins.get(member_key(item)) or per_target) if per_target else ()
            private = {key: item.pop(key) for key in ("linux_birth", "markers", "held") if key in item}
            for target in targets:
                per_target[target][bucket].append(item)
            if item["birth"]:
                member = {"pid": item["pid"], "birth": item["birth"], **private}
                if item.get("reason") == held_reason:
                    member["held"] = True
                known.append(member)
                for target in targets:
                    per_target[target]["known"].append(member)
    if any("markers" in item or "linux_birth" in item or item.get("held") for item in known):
        outcome["_retry_proof"] = merge_members((), known)


def confirms_scope_link(pid: int, identity: _Identity, view: Mapping[str, Any], read: Any) -> bool:
    """While the member is held, follow only census links that still reach an independent recorded root."""
    members, seen = view["members"], set()

    def live(number):
        answer = read([number]).get(number)
        row = members[number]
        if (answer and answer.state == IDENTITY_ALIVE and answer.birth == row.birth
                and (not row.linux_birth or row.linux_birth == answer.linux_birth)):
            return answer
        return None

    while pid not in seen:
        seen.add(pid)
        row = members[pid]
        if row.linux_birth and row.linux_birth != identity.linux_birth:
            break
        if identity.pgid == row.pgid and row.pgid in view["leaders"]:
            leader = live(row.pgid)
            if leader and leader.pgid == row.pgid:
                return True
        if not view["parents"] or identity.ppid != row.ppid or row.ppid not in members:
            break
        pid = row.ppid
        identity = live(pid)
        if not identity:
            break
        if pid in view["parents"]:
            return True
    return False


# --- macOS/BSD: ps is the only kernel-state reader

def _ps_identities(pids: List[int], timeout: float = _BIRTH_TIMEOUT_SEC) -> Dict[int, _Identity]:
    try:
        out = subprocess.run(["ps", "-o", "pid=,pgid=,lstart=,state=", "-p", ",".join(str(pid) for pid in pids)],
                             capture_output=True, text=True, errors="replace", timeout=timeout,
                             env=_ps_env())
    except Exception:
        return {pid: _Identity(IDENTITY_UNREADABLE) for pid in pids}
    # macOS ``ps -p`` exits 1 whenever ANY listed pid is missing (the others' rows still
    # print, and the missing are answered absent below); anything else is no answer.
    if out.returncode not in (0, 1):
        return {pid: _Identity(IDENTITY_UNREADABLE) for pid in pids}
    found: Dict[int, _Identity] = {}
    for line in (out.stdout or "").splitlines():
        match = _IDENTITY_ROW_RE.match(line)
        if match:
            pid, pgid, birth, state = match.groups()
            found[int(pid)] = _Identity(_state_letter(state), birth.strip(), int(pgid))
    return {pid: found.get(pid, _Identity(IDENTITY_ABSENT)) for pid in pids}


def read_identities(pids: Iterable[int], *, timeout: Optional[float] = None) -> Dict[int, _Identity]:
    """One batched identity read (``alive``/``zombie`` with birth and pgid, ``absent`` or
    ``unreadable``) for ``pids``: Linux from ``/proc``, macOS from ONE ``ps -p a,b,c`` (``timeout``
    bounds it; its own bound otherwise)."""
    wanted = sorted({int(pid) for pid in pids if int(pid) > 0})
    if not wanted:
        return {}
    if _pl.IS_WINDOWS:
        return {pid: _Identity(IDENTITY_UNREADABLE) for pid in wanted}
    if os.path.isdir("/proc"):
        return {pid: _proc_identity(pid) for pid in wanted}
    return _ps_identities(wanted, _BIRTH_TIMEOUT_SEC if timeout is None else max(0.0, timeout))


def measure_birth(pid: int) -> str:
    """The LIVE birth text of ``pid``: ``""`` when gone, a zombie, or unmeasurable (a
    liveness answer for callers that only need "is this exact process still running")."""
    identity = read_identities([pid]).get(int(pid))
    return identity.birth if identity is not None and identity.state == IDENTITY_ALIVE else ""


def birth_text(pid: int) -> str:
    """The birth text as the table still shows it, a zombie's included (``""`` when gone
    or unmeasurable): the identity a group RECORD needs for a leader that already exited."""
    identity = read_identities([pid]).get(int(pid))
    return identity.birth if identity is not None and identity.state in (IDENTITY_ALIVE, IDENTITY_ZOMBIE) else ""


def census(markers: Iterable[str] = (), *, env_rows: Any = None,
           timeout: float = _CENSUS_TIMEOUT_SEC) -> Optional[Dict[int, _Row]]:
    """One snapshot of the live process table: pid, ppid, pgid, birth, state and which
    of ``markers`` each process visibly carries. ``None`` when the table could not be
    read (unknown, never empty). Linux reads ``/proc`` (no ``ps`` needed); macOS reads
    the one ``ps -E`` column that mixes argv and environment (module docstring: residual).
    Without markers no environment is read on either system: on macOS that drops ``-E``,
    whose per-process argument-area read dominates the table's cost on a busy host.
    ``env_rows(rows)`` (macOS) names, from the whole table, the only pids whose environment
    a marker read covers, in one ``ps -E -p`` batch; the others report ``markers=None`` (not
    read). Linux reads every ``/proc/<pid>/environ`` as before: a subreaper can adopt an
    orphan there. ``timeout`` bounds the whole read, both ``ps`` of a targeted one (a caller
    inside a shutdown's grace passes its share); expiring is a failed read."""
    if _pl.IS_WINDOWS:
        return None
    wanted = {str(marker) for marker in markers if marker}
    assignments = {f"{marker}={SCOPE_VALUE}" for marker in wanted}
    if os.path.isdir("/proc"):
        return _proc_rows(assignments, wanted)
    if _birth_zone() is False:
        return None  # each row carries the instant its birth names: unknown without the zone
    targeted, began = bool(wanted) and env_rows is not None, time.monotonic()
    columns = ["-E", "-ww", "-A", "-o", "pid=,ppid=,pgid=,lstart=,state=,command="] if wanted and not targeted else [
        "-A", "-o", "pid=,ppid=,pgid=,lstart=,state="]
    try:
        out = subprocess.run(["ps", *columns],
                             capture_output=True, text=True, errors="replace",
                             timeout=timeout, env=_ps_env())
    except Exception:
        return None
    if out.returncode != 0:
        return None
    rows: Dict[int, _Row] = {}
    for line in (out.stdout or "").splitlines():
        match = _CENSUS_ROW_RE.match(line)
        if not match:
            continue
        pid, ppid, pgid, birth, state, rest = match.groups()
        words = set(rest.split())
        rows[int(pid)] = _Row(int(pid), int(ppid), int(pgid), birth.strip(), birth_epoch(birth),
                              _state_letter(state), {marker for marker in wanted if f"{marker}={SCOPE_VALUE}" in words})
    if targeted and rows:
        chosen = sorted({int(pid) for pid in env_rows(rows)} & set(rows))
        left = timeout - (time.monotonic() - began)
        found = (_ps_markers(chosen, wanted, left) if left > 0 else None) if chosen else {}
        if found is None:
            return None  # the environments asked for could not be read: the table is unknown, never clean
        for pid, row in rows.items():
            row.markers = found.get(pid, set()) if pid in found else None
    return rows or None


def _ps_markers(pids: List[int], wanted: set, timeout: float = _CENSUS_TIMEOUT_SEC) -> Optional[Dict[int, set]]:
    """``{pid: markers}`` for the listed pids from one ``ps -E -p`` read (macOS); a pid the read
    no longer shows is absent from the answer; ``None`` when the read itself failed."""
    try:
        out = subprocess.run(["ps", "-E", "-ww", "-o", "pid=,command=", "-p", ",".join(str(pid) for pid in pids)],
                             capture_output=True, text=True, errors="replace", timeout=timeout,
                             env=_ps_env())
    except Exception:
        return None
    if out.returncode not in (0, 1):  # 1: some listed pid is gone, the others still print
        return None
    found: Dict[int, set] = {}
    for line in (out.stdout or "").splitlines():
        head, _, rest = line.strip().partition(" ")
        if head.isdigit():
            words = set(rest.split())
            found[int(head)] = {marker for marker in wanted if f"{marker}={SCOPE_VALUE}" in words}
    return found


def leader_facts(pid: int, *, record: Optional[dict] = None) -> Tuple[int, str]:
    """``(pgid, birth)`` of a just-spawned session leader, zombie-visible: the shell may
    have exited before its row is written, and ``os.getpgid`` refuses a corpse (ESRCH on
    macOS). Every seam spawns with ``start_new_session``, so a leader the table no longer
    shows at all still led the group that bears its pid (structural); its birth is then
    unrecorded, which rule 2 treats as "cannot vouch for a live leader"."""
    identity = read_identities([pid]).get(int(pid))
    if identity is not None and identity.state in (IDENTITY_ALIVE, IDENTITY_ZOMBIE):
        if record is not None and identity.linux_birth:
            record["linux_birth"] = identity.linux_birth
        return (identity.pgid or int(pid)), identity.birth
    return int(pid), ""


def live_task_scope_pids(drive_root: Any, task_id: str) -> List[int]:
    """Live command-scoped PIDs for this task (birth-checked, excluding worker/MCP direct children)."""
    if _pl.IS_WINDOWS or not drive_root or not task_id:
        return []
    from ouroboros.process_scope import _record_markers, scope_members, task_scope_path
    from ouroboros.utils import read_json_dict

    record = read_json_dict(task_scope_path(drive_root, task_id))
    if not record or (record.get("cleanup") or {}).get("state") == "kept":
        return []
    groups = [g for g in (record.get("groups") or []) if isinstance(g, dict)]
    markers = set(_record_markers(record))
    if not groups and not markers:
        return []
    table = census(markers, timeout=3.0)
    if not table:
        return []
    self_pid = os.getpid()
    exclude = {self_pid, os.getppid(), 1}
    try:
        exclude.add(os.getpgrp())
    except OSError:
        pass
    # Direct children of the live worker outside recorded command groups (e.g. task-session stdio
    # MCP servers) and their subtrees are owned by the loop lifecycle, not background shell commands.
    recorded_pgids = {int(g.get("pgid") or 0) for g in groups} - {0}
    direct = {pid for pid, row in table.items() if row.ppid == self_pid and row.pgid not in recorded_pgids}
    frontier = set(direct)
    while frontier:
        nxt = {pid for pid, row in table.items() if row.ppid in frontier and pid not in direct}
        direct |= nxt
        frontier = nxt
    exclude |= direct
    found = scope_members(
        table, markers=markers, groups=groups,
        scope_start_epoch=float(record.get("minted_epoch") or 0.0),
        exclude=exclude,
    )
    members = found.get("members") or {}
    return sorted(pid for pid, row in members.items() if row.state == IDENTITY_ALIVE)


def kept_by_service_teardown_outcome(row: Any) -> Optional[Dict[str, Any]]:
    """Return a settled non-reaping scope outcome when a completed POSIX task explicitly keeps services."""
    if _pl.IS_WINDOWS or not isinstance(row, dict) or str(row.get("status") or "") != "completed":
        return None
    if str((row.get("metadata") or {}).get("service_teardown") or "").strip().lower() != "keep":
        return None
    return {
        "coverage": "kept_by_service_teardown", "ended": [], "already_gone": [], "survivors": [],
        "unverified": [], "groups_reused": [], "groups_gone": [], "captured_gone": [],
        "census_failed": False, "settled": True, "kept_by_service_teardown": True,
    }


def member_record(view, pid, *, held=False):
    """Write the same evidence before a stop and when keeping a service for later."""
    member = {"pid": pid, "birth": view["members"][pid].birth}
    if held:
        member["held"] = True
    if pid in view["linked"]:
        member["linux_birth"] = view["linked"][pid]
    if _pl.IS_LINUX and pid in view["marked"]:
        member["markers"] = sorted(view["marked"][pid])
    return member


def _kept_members(found) -> List[Dict[str, Any]]:
    return [member_record(found, pid) for pid, row in found["members"].items() if row.state == IDENTITY_ALIVE and row.birth]


def member_marks(names: Any, previous: Optional[set] = None) -> set:
    """Combine alternative marker sightings. An unreadable requirement stays unsatisfied."""
    valid = set(names) if isinstance(names, list) and all(isinstance(name, str) and is_scope_name(name)
                                                          for name in names) else set()
    if previous is None:
        return valid
    return valid | previous if valid and previous else set()


def merge_members(current, observed, judged=(), *, stale=False):
    """Fold observations of one birth without borrowing proof from another in the same second.

    A coarser copy can keep the one stronger token. A judgement of that copy alone cannot
    discharge a stronger record that arrived meanwhile. Holds survive a matching observation.
    """
    saved = [m for m in current or () if isinstance(m, Mapping)]
    answer = [m for m in observed or () if isinstance(m, Mapping)]
    measured = {member_key(m) for m in judged or () if isinstance(m, Mapping)}
    tokens = {}
    for m in [*saved, *answer]:
        pid, birth, token = member_key(m)
        if token:
            tokens.setdefault((pid, birth), set()).add(token)

    def name(m):
        pid, birth, token = member_key(m)
        exact = tokens.get((pid, birth), ())
        return pid, birth, next(iter(exact)) if not token and len(exact) == 1 else token

    named, answered = {name(m) for m in saved}, {name(m) for m in answer}
    merged = {}
    for m in [*answer, *saved]:
        key = name(m)
        if key not in answered and member_key(m) in measured:
            continue
        item = merged.setdefault(key, {"pid": key[0], "birth": str(m.get("birth") or "")})
        if m.get("held") or stale and key not in named:
            item["held"] = True
        if key[2] or "linux_birth" in m:
            item["linux_birth"] = key[2]
        if "markers" in m:
            previous = set(item["markers"]) if "markers" in item else None
            item["markers"] = sorted(member_marks(m["markers"], previous))
    return list(merged.values())


def _merge_known_members(existing: Any, *batches: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [m for m in merge_members((), [m for batch in (existing or (), *batches) for m in batch]) if m["pid"] > 1]


def try_keep_task_scope(path: Any, drive_root: Any, task_id: str, row: Any, claimed: Mapping[str, Any],
                        reason: str, previous_cleanup: Mapping[str, Any], record_fn: Any) -> Optional[Dict[str, Any]]:
    """If a completed POSIX task explicitly requested service_teardown='keep', pin live (pid, birth) for Panic and drop group reuse."""
    outcome = kept_by_service_teardown_outcome(row)
    if outcome is None:
        return None
    from ouroboros.process_scope import _record_markers, _retire_record, _saved_members, outcome_digest, scope_members
    from ouroboros.utils import update_json_locked, utc_now_iso

    marker = str(claimed.get("marker") or "")
    markers = set(_record_markers(claimed))
    groups = [g for g in (claimed.get("groups") or []) if isinstance(g, dict)]
    captured = _saved_members(claimed)
    table = census(markers, timeout=3.0)
    live_known: List[Dict[str, Any]] = []
    unverified_captured: List[Dict[str, Any]] = []
    has_unverified = False
    if table is not None:
        found = scope_members(table, markers=markers, groups=groups, captured=captured,
                              scope_start_epoch=float(claimed.get("minted_epoch") or 0.0),
                              exclude={os.getpid(), 1})
        live_known = _kept_members(found)
        unverified_captured = [dict(m) for m in (found.get("captured_unverified") or []) if isinstance(m, Mapping)]
        has_unverified = bool(unverified_captured) or any(
            r.state == IDENTITY_ALIVE and not r.birth for r in (found.get("members") or {}).values()
        )
    facts = {**outcome, "marker_role": "task", "reason": reason, "settled_at": utc_now_iso()}
    digest = outcome_digest(outcome)
    recorded = digest == str(previous_cleanup.get("last_digest") or "") or bool(record_fn(drive_root, task_id, facts))
    if recorded:
        if table is not None and not live_known and not has_unverified:
            _retire_record(path, marker)
        else:
            drop_groups = table is not None and not has_unverified
            kept_state = {"state": "kept", "reason": "service_teardown_keep", "settled_at": facts["settled_at"], "last_digest": digest}
            try:
                update_json_locked(
                    path,
                    lambda cur: {**cur, "cleanup": kept_state,
                                 "groups": ([] if drop_groups else cur.get("groups") or []),
                                 "known_members": (
                                     _merge_known_members(live_known, unverified_captured)
                                     if drop_groups
                                     else _merge_known_members(cur.get("known_members"), live_known, unverified_captured)
                                 )}
                    if str((cur or {}).get("marker") or "") == marker else None,
                )
            except (OSError, TimeoutError, ValueError):
                pass
    return facts


def prune_kept_task_scope(path: Any, record: Mapping[str, Any]) -> None:
    """Retire a kept task-scope record once every pinned (pid, birth) and marker descendant has exited (no signals sent)."""
    try:
        _prune_kept_task_scope_inner(path, record)
    except Exception:
        pass


def _prune_kept_task_scope_inner(path: Any, record: Mapping[str, Any]) -> None:
    from ouroboros.process_scope import _record_markers, _retire_record, _saved_members, scope_members
    from ouroboros.utils import update_json_locked

    marker = str(record.get("marker") or "")
    markers = set(_record_markers(record))
    groups = [g for g in (record.get("groups") or []) if isinstance(g, dict)]
    if groups:
        table = census(markers, timeout=2.0)
        if table is None:
            return
        found = scope_members(table, markers=markers, groups=groups, captured=_saved_members(record),
                              scope_start_epoch=float(record.get("minted_epoch") or 0.0),
                              exclude={os.getpid(), 1})
        unverified_captured = [dict(m) for m in (found.get("captured_unverified") or []) if isinstance(m, Mapping)]
        live_known = _kept_members(found)
        has_unverified = bool(unverified_captured) or any(
            r.state == IDENTITY_ALIVE and not r.birth for r in (found.get("members") or {}).values()
        )
        if has_unverified:
            return
        if not live_known:
            _retire_record(path, marker)
            return
        try:
            update_json_locked(
                path,
                lambda cur: {**cur, "groups": [], "known_members": _merge_known_members(live_known)}
                if str((cur or {}).get("marker") or "") == marker else None,
            )
        except (OSError, TimeoutError, ValueError):
            pass
        return
    members = [m for m in (record.get("known_members") or []) if isinstance(m, dict) and int(m.get("pid") or 0) > 1]
    if members:
        ids = read_identities([int(m["pid"]) for m in members])
        if not all(
            (ident := ids.get(int(m["pid"]))) is not None
            and (ident.state == IDENTITY_ABSENT or (ident.state in (IDENTITY_ALIVE, IDENTITY_ZOMBIE)
                                                    and member_matches(m, ident) is False))
            for m in members
        ):
            return
    if markers:
        table = census(markers, timeout=2.0)
        if table is None:
            return
        found = scope_members(table, markers=markers, groups=(), captured=(),
                              scope_start_epoch=float(record.get("minted_epoch") or 0.0),
                              exclude={os.getpid(), 1})
        if found.get("members") or found.get("captured_unverified"):
            return
    _retire_record(path, marker)


def live_task_scope_notice(ctx: Any, drive_root: Any, task_id: str) -> str:
    """One factual finish-door line when task-scoped command processes are still alive (POSIX, non-keep)."""
    meta = getattr(ctx, "task_metadata", None) or {}
    if isinstance(meta, dict) and str(meta.get("service_teardown") or "").strip().lower() == "keep":
        return ""
    try:
        scope_drive = (meta.get("budget_drive_root") if isinstance(meta, dict) else None) or getattr(ctx, "budget_drive_root", None) or drive_root
        pids = live_task_scope_pids(scope_drive, task_id)
    except Exception:
        return ""
    if not pids:
        return ""
    listed = ", ".join(str(p) for p in pids[:10]) + (f" (+{len(pids) - 10} more)" if len(pids) > 10 else "")
    return (f"Live command processes (PIDs {listed}): these end when this task finishes; "
            "to leave a service running after completion, start it with start_service(keep_alive=true).")


__all__ = [
    "IDENTITY_ABSENT", "IDENTITY_ALIVE", "IDENTITY_UNREADABLE", "IDENTITY_ZOMBIE", "INSTALL_SCOPE_PREFIX",
    "LAUNCH_SCOPE_PREFIX", "RUN_SCOPE_PREFIX", "SCOPE_NAME_RE", "SCOPE_VALUE", "TASK_SCOPE_PREFIX", "birth_epoch",
    "birth_text",
    "canonical_birth", "census", "env_scope_name", "installation_scope_entries", "is_launch_marker", "is_scope_name",
    "launch_id", "kept_by_service_teardown_outcome", "leader_facts", "live_task_scope_notice", "live_task_scope_pids",
    "lstart_text", "prune_kept_task_scope", "try_keep_task_scope",
    "measure_birth", "mint_marker", "parse_proc_stat", "read_identities", "scope_entries", "shed_scopes",
]
