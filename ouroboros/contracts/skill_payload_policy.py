"""Shared skill-payload path resolution policy."""

from __future__ import annotations

import json
import os
import re
import shlex
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator, Optional
from contextlib import suppress

from ouroboros.contracts.skill_manifest import canonical_skill_name
from ouroboros.contracts.task_constraint import TaskConstraint, normalize_task_constraint
from ouroboros.utils import safe_relpath

SKILL_PAYLOAD_BUCKETS = frozenset({
    "external",
    "clawhub",
    "ouroboroshub",
})

SKILL_PAYLOAD_ALL_BUCKETS = frozenset({
    "native",
    *SKILL_PAYLOAD_BUCKETS,
})

SKILL_PAYLOAD_CONTROL_FILENAMES = frozenset({
    ".clawhub.json",
    ".ouroboroshub.json",
    ".self_authored.json",
    ".seed-origin",
    "skill.openclaw.md",
})

SKILL_PAYLOAD_CONTROL_DIRNAMES = frozenset({
    ".ouroboros_env",
    "node_modules",
    "__pycache__",
})

PRESENCE_PROFILE_STATE_FILENAME = "presence_profile_state.json"
PRESENCE_PROFILE_STATE_STEM = "presence_profile_state"

SKILL_OWNER_STATE_FILENAMES = frozenset({
    "enabled.json",
    "grants.json",
    "review.json",
    "review_job.json",
    "review_history.jsonl",
    "accepted_rebuttals.json",
    "clawhub.json",
    # OuroborosHub publication receipt: forging it would fake the owner's
    # submission history on the Skills cards and silence the Use Hub version
    # confirmation's no-record warning.
    "ouroboroshub.json",
    "self_authored.json",
    "auth_token.json",
    # Owner/lifecycle state: forged deps.json would bypass dependency gates.
    "deps.json",
    # Durable health vector (live->broken regression memory); forging it would
    # mask a regression or fake recovery.
    "health.json",
    # Owner attestation (C1, v6.39): an owner-only "skip the LLM review for my own
    # skill" marker. The agent must NEVER forge it — that would self-bypass the immune
    # system's expensive review. Owner-issued via the owner-only endpoint only.
    "owner_attestation.json",
    # Host-owned presence selections and local runtime overrides. A behavior
    # skill may read its resolved projection, but payload/runtime writes must
    # not be able to forge the owner's confirmed capability mapping.
    PRESENCE_PROFILE_STATE_FILENAME,
    # Uninstall tombstone (CPL4-C11): forging it would let the agent mark a
    # live skill payload-gone and have the startup sweep clear its owner state.
    "uninstalled.json",
    # Install record and owner edit (skills sources v4): the review gate reads
    # them as acceptance facts (trusted source basis, owner edit of exact bytes),
    # so a forged copy would let a payload authorize itself.
    "install.json",
    "owner_edit.json",
    # The previous release kept while an update waits for its review, with that
    # release's review, grants and enablement; startup may restore them from it,
    # so a forged copy would carry acceptance past the same gate.
    "update_backup.json",
    # A post-Reset starter landing's journal: it names the record (and a registry folder's provenance) a retry
    # writes for the published folder, so a forged one would let a payload grant itself an install record.
    "starter_landing.json",
})

SKILL_GRANT_RECEIPTS_FILENAME = "skill_grant_receipts.json"
_SKILL_ACTIVATION_JOURNAL_DIRNAME = "skill_activations"

# The files under the person's home where a skill's connections write entries of their own into other programs'
# settings, by skill and connection. The only source of such paths: the skill writes by it, and before the host removes
# the scripts those entries run (uninstall, its sweep, Reset) it opens these files and no others, whatever a manifest,
# the skill's record or an uninstall mark says. A row stays after its skill is retired: an entry may still stand.
SKILL_OUTSIDE_SETTINGS = {
    "desktop_agents": {
        "cursor_hooks": (".cursor/hooks.json",),
        "antigravity_sidecar": (".gemini/config/sidecars/ouroboros-bridge/sidecar.json", ".gemini/config/config.json"),
    },
}
# Of those files, the ones whose entries' ``command`` is one command line even beside an ``args`` list: Cursor runs
# a hook's ``command`` through its shell and gives it no argument list. In any other, ``command`` with ``args`` is a
# program and its decoded arguments (Antigravity's sidecar). ``names_folder`` reads each file so (``reads_argv``).
COMMAND_LINE_SETTINGS = frozenset({".cursor/hooks.json"})
# What such a skill keeps in its state directory, read there by the host: the record of what it wrote, the folder of the
# scripts those entries run, and the lock (SQLite's exclusive one) each of its changes holds.
CONNECTION_RECORD = "registrations.json"
CONNECTION_COPIES = "entry"
CONNECTION_LOCK = "connect.lock"


def operator_home() -> Path:
    """The home whose files ``SKILL_OUTSIDE_SETTINGS`` names: the person's own. A scoped engine HOME names the real one
    in ``CLAUDEXOR_OPERATOR_HOME``. The connecting skill writes there and the host's uninstall and Reset look there, by
    this one reading."""
    named = os.environ.get("CLAUDEXOR_OPERATOR_HOME", "").strip()
    return Path(named) if named else Path.home()


# A path in another program's settings, read in the forms a connecting skill writes. A decoded word is compared whole,
# its whitespace, quotes and backslashes kept: an array's element, and a program with its argument list (``command``
# with ``args``, as Antigravity's sidecar). A command line is read as one too and split into its words: an object's
# other string (a Cursor hook's ``command``), and a shell's script after its flag, one wrapper deep (``bash -c '...'``,
# ``pwsh -Command '...'``, ``cmd /c ...``), either as a decoded argument or inside a command line. Its words are POSIX
# shell words (``shlex``), or for a Windows folder PowerShell's quoted literals (single-quoted ones double each of its
# four single quotes, double-quoted ones ``"``, as in the call ``& '...'``) and words split as Windows does, with no
# backslash escapes. Nothing is run or expanded: variables, globs, ``--flag=path`` and other custom shell syntax are not
# read as a path.
_PS_QUOTES = "'\u2018\u2019\u201a\u201b"
_PS_STRING = re.compile(f"[{_PS_QUOTES}]((?:[^{_PS_QUOTES}]|[{_PS_QUOTES}]{{2}})*)[{_PS_QUOTES}]|\"((?:[^\"]|\"\")*)\"")
_PS_DOUBLED = re.compile(f"([{_PS_QUOTES}])[{_PS_QUOTES}]")
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_WINDOWS_PATH = re.compile(r"[A-Za-z]:[\\/]|[\\/]{2}[^\\/]")
_POSIX_SCRIPT = re.compile(r"-[a-z]*c")  # ``-c``, alone or last among single-letter flags (``-lc``)
_SCRIPT_FLAG = {**dict.fromkeys(("sh", "bash", "zsh", "dash", "ksh"), _POSIX_SCRIPT),
                **dict.fromkeys(("pwsh", "powershell"), re.compile(r"-c(?:ommand)?", re.IGNORECASE)),
                "cmd": re.compile(r"/[ck]", re.IGNORECASE)}  # by the shell's file name, without ``.exe``


def reads_argv(file: object) -> bool:
    """Whether the settings file ``file`` (under any home) reads ``command`` with ``args`` as a program and its
    arguments: every file but those in ``COMMAND_LINE_SETTINGS``."""
    path = str(file).replace("\\", "/")
    return not any(path == tail or path.endswith("/" + tail) for tail in COMMAND_LINE_SETTINGS)


def json_strings(text: str) -> tuple:
    """Every complete JSON string still in ``text``, a settings file that is no longer JSON as a whole. A tuple: where
    each stood is lost, so ``names_folder`` reads each both whole and as a command line."""
    found = []
    for literal in _JSON_STRING.findall(text):
        with suppress(ValueError):
            found.append(json.loads(literal))
    return tuple(found)


def _scripted(words: list, at: int) -> bool:
    """Whether ``words[at]`` is the script a shell runs as a command line: the word after its flag, where the first
    word names that shell (``_SCRIPT_FLAG``)."""
    if at < 2 or not isinstance(words[0], str) or not isinstance(words[at - 1], str):
        return False
    flag = _SCRIPT_FLAG.get(re.split(r"[\\/]", words[0])[-1].lower().removesuffix(".exe"))
    return bool(flag and flag.fullmatch(words[at - 1]))


def _strings(value: object, argv: bool = True) -> Iterator[tuple]:
    """Each string in a JSON value, and whether it is read as a command line (in the forms above): a bare string and
    an object's string are; a program, each of its arguments and an array's element are one decoded word, except a
    shell's script (``_scripted``); a tuple's strings (``json_strings``) are. Without ``argv`` (a file in
    ``COMMAND_LINE_SETTINGS``) an object's ``command`` stays a command line beside an ``args`` list."""
    stack = [(value, True)]
    while stack:
        item, command = stack.pop()
        if isinstance(item, str):
            yield item, command
        elif isinstance(item, tuple):
            stack.extend((inner, True) for inner in item)
        elif isinstance(item, dict):
            program, args = item.get("command"), item.get("args")
            if argv and isinstance(program, str) and isinstance(args, list):  # a program with its argument list
                stack.append(([program, *args], False))
                item = {key: inner for key, inner in item.items() if key not in ("command", "args")}
            stack.extend((inner, True) for inner in item.values())
        elif isinstance(item, list):
            stack.extend((inner, _scripted(item, at)) for at, inner in enumerate(item))


def _words(text: str, windows: bool, wrapped: int = 1) -> Iterator[str]:
    yield text
    call = text.lstrip().startswith("&")
    if call or windows:  # PowerShell's quoted literals, each read once
        for found in _PS_STRING.finditer(text):
            single = found.group(1)
            yield _PS_DOUBLED.sub(r"\1", single) if single is not None else found.group(2).replace('""', '"')
        if call and not windows:
            return
    try:
        words = shlex.split(text, posix=not windows)
    except ValueError:
        return
    for at, word in enumerate(words):
        if windows and len(word) > 1 and word[0] == word[-1] and word[0] in "\"'":
            words[at] = word = word[1:-1]  # a quoted Windows word, its quotes kept by the non-POSIX split
        if wrapped and _scripted(words, at):
            yield from _words(word, windows, wrapped - 1)
        else:
            yield word


def _parts(path: str, windows: bool) -> list:
    """A path's components below its root marker; on Windows either separator and any case."""
    split = re.split(r"[\\/]", path.casefold()) if windows else path.split("/")
    return ["/" if path[:1] in ("/\\" if windows else "/") else ""] + [p for p in split if p not in ("", ".")]


def names_folder(value: object, folder: str, *, argv: bool = True) -> bool:
    """Whether ``value`` (a JSON value: a settings file, an entry, one string) holds, as a whole string or as one word
    of a command in the forms above, a path that starts with ``folder``'s components and goes inside it. Every
    character of a component counts (``profile-a``, ``profile.a``, ``O'Brien`` and ``OBrien`` stay apart; a POSIX
    backslash is a letter, also in a decoded argument such as ``/h/a\\b`` or ``/h/a\\ b``), and a path that merely ends
    with the folder's is another. ``argv``: the file's form (``reads_argv``). The skill's connections and the host's
    uninstall and Reset decide by this one reading which entries run a script of that folder."""
    folder = str(folder)
    windows = bool(_WINDOWS_PATH.match(folder))
    want = _parts(folder, windows)
    if len(want) < 2:
        return False
    for text, command in _strings(value, argv):
        for word in _words(text, windows) if command else (text,):
            have = _parts(word, windows)
            if len(have) > len(want) and have[:len(want)] == want:
                return True
    return False


def skill_state_dir_path(data_root: Path, name: str) -> Path:
    """Canonical per-skill state address; constructing it never creates directories."""
    return Path(data_root) / "state" / "skills" / canonical_skill_name(name)


def skill_grant_receipts_path(data_root: Path) -> Path:
    """Host-only grant continuity ledger outside the state handed to any one skill."""
    return Path(data_root) / "state" / SKILL_GRANT_RECEIPTS_FILENAME


def skill_activation_journal_dir(data_root: Path) -> Path:
    """Host-only replacement transaction journals, outside each skill's state."""
    return Path(data_root) / "state" / _SKILL_ACTIVATION_JOURNAL_DIRNAME


def _is_grant_receipts_filename(name: str) -> bool:
    name = name.lower()
    return name in {SKILL_GRANT_RECEIPTS_FILENAME, SKILL_GRANT_RECEIPTS_FILENAME + ".lock"} or name.startswith(
        f".{SKILL_GRANT_RECEIPTS_FILENAME}.tmp.")


SKILL_OWNER_STATE_STEMS = (
    "grants",
    "review",
    "review_job",
    "review_history",
    "accepted_rebuttals",
    "enabled",
    "clawhub",
    "ouroboroshub",
    "deps",
    "self_authored",
    "auth_token",
    "health",
    "owner_attestation",
    PRESENCE_PROFILE_STATE_STEM,
    "uninstalled",
    "install",
    "owner_edit",
    "update_backup",
    "starter_landing",
)


class SkillPayloadPathError(ValueError):
    """Raised when a path cannot be confined to a skill payload."""


@dataclass(frozen=True)
class SkillPayloadTarget:
    bucket: str
    skill: str
    payload_root: Path
    target_path: Path
    rel_path: str
    control_plane: bool = False


@dataclass(frozen=True)
class PayloadShortFormDecision:
    """Resolution decision for optional ``bucket`` + ``skill_name`` edit args."""

    constraint: Optional[TaskConstraint] = None
    error: str = ""
    ignored_reason: str = ""


_OPTIONAL_ARG_SENTINELS = frozenset({
    "__omit__",
    "<omit>",
    "__none__",
    "<none>",
    "null",
    "none",
    "undefined",
})

_DATA_ROOT_PREFIXES = frozenset({
    "archive",
    "logs",
    "memory",
    "skills",
    "state",
    "task_results",
    "uploads",
})

_DATA_ROOT_FILENAMES = frozenset({
    "settings.json",
})


def _clean_optional_short_form_arg(value: str) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in _OPTIONAL_ARG_SENTINELS else text


def _clean_data_rel(raw: str) -> str:
    norm = str(raw or "").replace("\\", "/").strip().lstrip("/")
    if norm.startswith("data/"):
        norm = norm[len("data/"):]
    return norm


def _constraint_payload_root(constraint: Optional[TaskConstraint]) -> str:
    tc = normalize_task_constraint(constraint)
    if not tc or not tc.has_selected_skill or not tc.payload_root:
        return ""
    return _clean_data_rel(tc.payload_root)


def _sanitize_skill_name(name: str) -> str:
    cleaned = "".join(
        ch if ch.isalnum() or ch in "-_." else "_" for ch in str(name or "").strip()
    )
    cleaned = cleaned.strip("._")
    return (cleaned or "_unnamed")[:64]


def _rel_from_raw(drive: Path, raw_path: str) -> tuple[str, bool]:
    raw = str(raw_path or "").strip()
    if not raw:
        return "", False
    candidate = Path(raw)
    if candidate.is_absolute():
        try:
            rel = candidate.resolve(strict=False).relative_to(drive)
        except ValueError as exc:
            raise SkillPayloadPathError("absolute path is outside data root") from exc
        return rel.as_posix(), True
    return _clean_data_rel(raw), False


def resolve_constrained_payload_path(
    drive_root: Path,
    constraint: TaskConstraint,
    path_text: str,
) -> Path:
    """Resolve a skill_repair path under its constrained payload root.

    This preserves the legacy ``task_constraint.resolve_payload_path``
    behavior and messages while making the payload-root bucket policy shared.
    """
    drive = Path(drive_root).resolve(strict=False)
    payload_root = safe_relpath(constraint.payload_root)
    payload_parts = PurePosixPath(payload_root).parts
    buckets = SKILL_PAYLOAD_ALL_BUCKETS if constraint.mode == "normal" else SKILL_PAYLOAD_BUCKETS
    if (
        len(payload_parts) != 3
        or payload_parts[0] != "skills"
        or payload_parts[1] not in buckets
    ):
        raise ValueError(
            "Repair payload root must be data/skills/{external,clawhub,ouroboroshub}/<skill>"
        )
    if constraint.skill_name and payload_parts[2] != constraint.skill_name:
        raise ValueError("Repair payload root does not match constrained skill name")
    base = (drive / payload_root).resolve(strict=False)
    raw = str(path_text or "").replace("\\", "/").strip().lstrip("/")
    if raw.startswith("data/"):
        raw = raw[len("data/"):]
    if raw.startswith("skills/") and raw != payload_root and not raw.startswith(payload_root + "/"):
        raise ValueError("Path points at a different skill payload")
    if raw == payload_root:
        raw = ""
    elif raw.startswith(payload_root + "/"):
        raw = raw[len(payload_root) + 1:]
    rel = safe_relpath(raw or ".")
    target = (base / rel).resolve(strict=False)
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError("Path escapes constrained skill payload") from exc
    return target


def resolve_skill_payload_target(
    drive_root: Path,
    path_text: str,
    *,
    constraint: Optional[TaskConstraint] = None,
    allow_short_relative: bool = False,
) -> SkillPayloadTarget:
    """Resolve *path_text* to a path confined inside one skill payload.

    Without a constraint, callers must pass an explicit data-skill path
    (``skills/<bucket>/<skill>/...`` or ``data/skills/...`` or an absolute
    path under ``drive_root``).  With a repair constraint and
    ``allow_short_relative=True``, short paths such as ``plugin.py`` resolve
    under the selected payload root.
    """

    drive = Path(drive_root).resolve(strict=False)
    rel, was_absolute = _rel_from_raw(drive, path_text)
    payload_root = _constraint_payload_root(constraint)
    tc = normalize_task_constraint(constraint)
    buckets = SKILL_PAYLOAD_ALL_BUCKETS if tc and tc.has_selected_skill and tc.mode == "normal" else SKILL_PAYLOAD_BUCKETS
    if payload_root:
        root_parts = PurePosixPath(payload_root).parts
        if len(root_parts) != 3 or root_parts[0] != "skills" or root_parts[1] not in buckets:
            raise SkillPayloadPathError("repair payload root must be data/skills/<bucket>/<skill>")
        if tc and tc.skill_name and root_parts[2] != _sanitize_skill_name(tc.skill_name):
            raise SkillPayloadPathError("repair payload root does not match constrained skill name")
        if rel in ("", ".", "./"):
            rel = payload_root
        elif rel.startswith("skills/"):
            if rel != payload_root and not rel.startswith(payload_root + "/"):
                raise SkillPayloadPathError("path points at a different skill payload")
        elif allow_short_relative and not was_absolute:
            rel = f"{payload_root}/{safe_relpath(rel or '.')}"
        else:
            raise SkillPayloadPathError("path must be explicit or payload-relative under the repair constraint")

    parts = PurePosixPath(rel).parts
    if len(parts) < 3 or parts[0] != "skills" or parts[1] not in buckets:
        raise SkillPayloadPathError("path must point inside data/skills/<bucket>/<skill>")
    if any(part in {"", ".", ".."} for part in parts):
        raise SkillPayloadPathError("path contains unsafe path segment")

    bucket, skill = parts[1], parts[2]
    payload = (drive / "skills" / bucket / skill).resolve(strict=False)
    suffix = PurePosixPath(*parts[3:]).as_posix() if len(parts) > 3 else "."
    target = (payload / safe_relpath(suffix)).resolve(strict=False)
    try:
        target.relative_to(payload)
    except ValueError as exc:
        raise SkillPayloadPathError("path escapes skill payload") from exc

    rel_inside = "." if suffix in ("", ".") else suffix
    rel_parts = [part.lower() for part in PurePosixPath(rel_inside).parts]
    control = any(
        part in SKILL_PAYLOAD_CONTROL_FILENAMES or part in SKILL_PAYLOAD_CONTROL_DIRNAMES
        for part in rel_parts
    )
    return SkillPayloadTarget(
        bucket=bucket,
        skill=skill,
        payload_root=payload,
        target_path=target,
        rel_path=rel_inside,
        control_plane=control,
    )


def is_skill_payload_path(
    drive_root: Path,
    path_text: str,
    *,
    constraint: Optional[TaskConstraint] = None,
    allow_short_relative: bool = False,
    allow_control_plane: bool = False,
) -> bool:
    try:
        target = resolve_skill_payload_target(
            drive_root,
            path_text,
            constraint=constraint,
            allow_short_relative=allow_short_relative,
        )
    except SkillPayloadPathError:
        return False
    return allow_control_plane or not target.control_plane


def is_skill_payload_control_filename(path_text: str) -> bool:
    name = PurePosixPath(str(path_text or "").replace("\\", "/")).name
    return name.lower() in SKILL_PAYLOAD_CONTROL_FILENAMES


def is_skill_owner_state_target(target: Path, data_root: Path) -> bool:
    """Protect host lifecycle and sign-in state, including whole reserved subtrees."""
    target_path = Path(target)
    raw_root = Path(data_root)
    root = raw_root.resolve(strict=False)
    resolved_target = target_path.resolve(strict=False)
    reserved = {"sign_in", _SKILL_ACTIVATION_JOURNAL_DIRNAME}
    subtree_pairs = [(target_path, raw_root), (target_path, root), (resolved_target, root)]
    if target_path.name not in ("", ".", ".."):
        subtree_pairs.append((target_path.parent.resolve(strict=False) / target_path.name, root))
    for candidate, base in subtree_pairs:
        with suppress(OSError, ValueError):
            parts = candidate.relative_to(base).parts
            if ".." not in parts and len(parts) >= 2 and parts[0].lower() == "state" and parts[1].lower() in reserved:
                return True
    for candidate in (target_path, resolved_target):
        if _is_grant_receipts_filename(candidate.name):
            with suppress(OSError):
                if candidate.parent.resolve(strict=False) == skill_grant_receipts_path(root).parent.resolve(strict=False):
                    return True
        with suppress(OSError, ValueError):
            parts = candidate.relative_to(root).parts
            if len(parts) == 2 and parts[0].lower() == "state" and _is_grant_receipts_filename(parts[1]):
                return True
            if (len(parts) == 4 and parts[0].lower() == "state" and parts[1].lower() == "skills"
                    and parts[-1].lower() in SKILL_OWNER_STATE_FILENAMES):
                return True
    if target_path.name.lower() not in SKILL_OWNER_STATE_FILENAMES:
        return False
    skills_state_root = root / "state" / "skills"
    if not skills_state_root.is_dir():
        return False
    with suppress(OSError):
        target_parent = target_path.parent.resolve(strict=False)
        for skill_state_dir in skills_state_root.iterdir():
            with suppress(OSError):
                if skill_state_dir.resolve(strict=False) == target_parent:
                    return True
    return False


def _is_skill_grant_receipts_alias(target: Path, root: Path) -> bool:
    with suppress(OSError):
        return target.samefile(skill_grant_receipts_path(root))
    return False


def _is_activation_journal_hardlink(target: Path, root: Path) -> bool:
    with suppress(OSError):
        info = target.stat()
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            for entry in skill_activation_journal_dir(root).iterdir():
                with suppress(OSError):
                    if target.samefile(entry):
                        return True
    return False


def is_skill_owner_state_alias(target: Path, data_root: Path) -> bool:
    """Return True for hardlinks/aliases to owner state files."""
    target_path = Path(target)
    root = Path(data_root).resolve(strict=False)
    if not target_path.exists():
        return False
    if _is_skill_grant_receipts_alias(target_path, root) or _is_activation_journal_hardlink(target_path, root):
        return True
    skills_state_root = root / "state" / "skills"
    if not skills_state_root.is_dir():
        return False
    for owner_state_file in skills_state_root.glob("*/*"):
        try:
            if owner_state_file.name.lower() in SKILL_OWNER_STATE_FILENAMES and owner_state_file.exists() and target_path.samefile(owner_state_file):
                return True
        except OSError:
            continue
    return False


def is_skill_owner_state_read_blocked(target: Path, data_roots: list[Path]) -> bool:
    """For a resolved generic read, exempt only the canonical per-skill review projection."""
    for root in data_roots:
        if target.is_relative_to(root) and is_skill_owner_state_target(target, root):
            parts = target.relative_to(root).parts
            if len(parts) != 4 or target != skill_state_dir_path(root, parts[2]) / "review.json":
                return True
    # The canonical address is insufficient if it names another owner-state inode. Check linked
    # files only, including copies named under ordinary project or user-file roots.
    with suppress(OSError):
        info = target.stat()
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            return any(is_skill_owner_state_alias(target, root) for root in data_roots)
    return False


def is_skill_control_plane_path(target: Path, data_root: Path) -> bool:
    """Return True for skill owner/provenance files blocked from generic writes."""
    target_path = Path(target)
    root = Path(data_root).resolve(strict=False)
    if (is_skill_owner_state_target(target_path, root) or _is_skill_grant_receipts_alias(target_path, root)
            or _is_activation_journal_hardlink(target_path, root)):
        return True

    payload_candidates = [target_path]
    with suppress(OSError):
        payload_candidates.append(target_path.resolve(strict=False))
    for candidate in payload_candidates:
        with suppress(OSError, ValueError):
            parts = candidate.relative_to(root).parts
            if (
                len(parts) >= 4
                and parts[0].lower() == "skills"
                and parts[1].lower() in SKILL_PAYLOAD_ALL_BUCKETS
            ):
                rel_tail = [part.lower() for part in parts[3:]]
                if (
                    any(part in SKILL_PAYLOAD_CONTROL_DIRNAMES for part in rel_tail)
                    or candidate.name.lower() in SKILL_PAYLOAD_CONTROL_FILENAMES
                ):
                    return True

    # Hardlink/inode defense for benign basenames pointing at protected sidecars.
    if not target_path.exists():
        return False
    with suppress(OSError, ValueError):
        parts = target_path.resolve(strict=False).relative_to(root).parts
        if len(parts) >= 4 and parts[0].lower() == "skills" and parts[1].lower() in SKILL_PAYLOAD_ALL_BUCKETS:
            payload_root = root / parts[0] / parts[1] / parts[2]
            for protected in payload_root.iterdir():
                try:
                    if protected.name.lower() in SKILL_PAYLOAD_CONTROL_FILENAMES and protected.exists() and protected.samefile(target_path):
                        return True
                except OSError:
                    continue
    skills_root = root / "skills"
    if not skills_root.is_dir():
        return False
    for bucket in SKILL_PAYLOAD_ALL_BUCKETS:
        bucket_root = skills_root / bucket
        if not bucket_root.is_dir():
            continue
        for protected in bucket_root.glob("*/*"):
            try:
                if (
                    protected.name.lower() in SKILL_PAYLOAD_CONTROL_FILENAMES
                    and protected.exists()
                    and protected.samefile(target_path)
                ):
                    return True
            except OSError:
                continue
    return False


def synthesize_payload_constraint(
    bucket: str,
    skill_name: str,
) -> Optional[TaskConstraint]:
    """Build a skill_repair constraint for valid bucket+skill_name short form."""
    b = _clean_optional_short_form_arg(bucket)
    raw_skill_name = _clean_optional_short_form_arg(skill_name)
    s = _sanitize_skill_name(raw_skill_name)
    if not b or not s or s == "_unnamed":
        return None
    if b not in SKILL_PAYLOAD_BUCKETS:
        return None
    return TaskConstraint(
        mode="skill_repair",
        skill_name=s,
        payload_root=f"skills/{b}/{s}",
    )


def _explicit_path_kind(path_text: str, *, repo_dir: Path, drive_root: Path) -> str:
    raw = str(path_text or "").replace("\\", "/").strip()
    if raw in ("", ".", "./"):
        return ""
    drive = Path(drive_root).resolve(strict=False)
    repo = Path(repo_dir).resolve(strict=False)
    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=False)
        try:
            resolved.relative_to(repo)
            return "repo"
        except ValueError:
            pass
        try:
            rel = resolved.relative_to(drive).as_posix()
        except ValueError:
            return ""
        return "skill" if rel.startswith("skills/") else "data"
    raw_lstripped = raw.lstrip("/")
    raw_lstripped_lower = raw_lstripped.lower()
    if raw_lstripped_lower.startswith("data/"):
        data_rel = raw_lstripped[len("data/"):]
        return "skill" if data_rel.lower().startswith("skills/") else "data"
    rel = _clean_data_rel(raw)
    rel_lower = rel.lower()
    if rel_lower.startswith("skills/"):
        return "skill"
    parts = PurePosixPath(rel).parts
    if not parts:
        return ""
    first_lower = parts[0].lower()
    if first_lower in _DATA_ROOT_PREFIXES or first_lower in _DATA_ROOT_FILENAMES:
        return "data"
    if (repo / parts[0]).exists():
        return "repo"
    return ""


_SKILL_MANIFEST_BASENAMES = frozenset({"skill.md", "skill.json"})


def _is_skill_create_signal(path_text: str) -> bool:
    """A missing payload is a typo for an arbitrary file but a legitimate NEW skill when the write IS
    the skill manifest at the payload ROOT (``SKILL.md``/``skill.json`` — NOT ``nested/SKILL.md`` and
    NOT an absolute path) — the explicit authoring signal. Keying CREATE on the root manifest (not on
    mere directory existence or a bare basename anywhere) restores light skill creation that the
    f705b37 blanket is_dir gate regressed, while a misspelled or nested path still errors (typo guard)."""
    raw = str(path_text or "").replace("\\", "/").strip()
    if raw.startswith("./"):
        raw = raw[2:]
    return "/" not in raw and raw.lower() in _SKILL_MANIFEST_BASENAMES


def is_skill_create_typo(*, payload_root: Path, bucket: str, rel_within_payload: str) -> bool:
    """Manifest-first typo guard SSOT, shared by the bucket/skill_name short-form and the explicit
    ``runtime_data`` ``skills/<bucket>/<skill>/...`` write path. A write into a NON-existent payload
    is a typo for an arbitrary file, but a legitimate NEW skill when it IS the root manifest
    (SKILL.md/skill.json) under bucket=external. Returns True when the write must be BLOCKED (missing
    payload, not a new-external-skill manifest) so neither entry point can silently mkdir a bogus
    payload from a misspelled name; writing into an EXISTING payload is always allowed."""
    if payload_root.is_dir():
        return False
    return not (bucket == "external" and _is_skill_create_signal(rel_within_payload))


def decide_payload_short_form(
    *,
    bucket: str,
    skill_name: str,
    path_text: str,
    repo_dir: Path,
    drive_root: Path,
) -> PayloadShortFormDecision:
    """Resolve optional skill short-form args without overriding explicit paths."""
    clean_bucket = _clean_optional_short_form_arg(bucket)
    clean_skill_name = _clean_optional_short_form_arg(skill_name)
    if not clean_bucket and not clean_skill_name:
        return PayloadShortFormDecision()
    kind = _explicit_path_kind(path_text, repo_dir=repo_dir, drive_root=drive_root)
    if kind:
        return PayloadShortFormDecision(
            ignored_reason=(
                f"ignored bucket/skill_name because {path_text!r} is an explicit "
                f"{kind} path"
            )
        )
    synth = synthesize_payload_constraint(clean_bucket, clean_skill_name)
    if synth is None:
        return PayloadShortFormDecision(
            error=(
                "bucket and skill_name must be supplied together; bucket must be "
                "one of external/clawhub/ouroboroshub (native excluded); "
                "skill_name must sanitize to a non-empty slug."
            )
        )
    payload_root = (Path(drive_root) / synth.payload_root).resolve(strict=False)
    # CREATE-from-scratch is for AGENT-authored skills only: the `external` bucket. The marketplace
    # buckets (clawhub/ouroboroshub) are installed FROM the marketplace, never authored into a
    # missing payload, so a missing marketplace payload stays an error (install it, don't create).
    # SSOT with the explicit runtime_data path via is_skill_create_typo (path_text is payload-relative).
    if is_skill_create_typo(payload_root=payload_root, bucket=clean_bucket, rel_within_payload=path_text):
        return PayloadShortFormDecision(
            error=(
                f"skill payload not found: {synth.payload_root}. "
                "Use an existing skill_name; for a NEW skill write its manifest (SKILL.md/skill.json) "
                "under bucket=external; or omit bucket/skill_name for a repo/data edit."
            )
        )
    return PayloadShortFormDecision(constraint=synth)


def cross_skill_redirect_error(
    existing_tc: Optional[TaskConstraint],
    synth_tc: Optional[TaskConstraint],
) -> str:
    """Reject bucket+skill_name when it would escape an active skill_repair task."""
    if not (existing_tc and synth_tc):
        return ""
    if not existing_tc.has_selected_skill:
        return ""
    if existing_tc.skill_name == synth_tc.skill_name:
        return ""
    return (
        f"a skill_repair task is active for {existing_tc.skill_name!r}; "
        f"cannot use bucket+skill_name args to redirect this call to "
        f"{synth_tc.skill_name!r}. Drop the bucket/skill_name args, or "
        f"finish/cancel the active repair task first."
    )


def constraint_bucket_skill(constraint: Optional[TaskConstraint]) -> tuple[str, str]:
    """Return the skill payload bucket/name implied by a repair constraint."""

    tc = normalize_task_constraint(constraint)
    if not tc or not tc.has_selected_skill or not tc.payload_root:
        return "", ""
    parts = PurePosixPath(_clean_data_rel(tc.payload_root)).parts
    if len(parts) >= 3 and parts[0] == "skills":
        return parts[1], parts[2]
    return "", tc.skill_name or ""


__all__ = [
    "SKILL_PAYLOAD_BUCKETS",
    "SKILL_PAYLOAD_ALL_BUCKETS",
    "SKILL_PAYLOAD_CONTROL_FILENAMES",
    "SKILL_PAYLOAD_CONTROL_DIRNAMES",
    "SKILL_OWNER_STATE_FILENAMES",
    "SKILL_GRANT_RECEIPTS_FILENAME",
    "SKILL_OUTSIDE_SETTINGS",
    "COMMAND_LINE_SETTINGS",
    "CONNECTION_RECORD",
    "CONNECTION_COPIES",
    "CONNECTION_LOCK",
    "skill_state_dir_path",
    "skill_grant_receipts_path",
    "skill_activation_journal_dir",
    "SKILL_OWNER_STATE_STEMS",
    "PRESENCE_PROFILE_STATE_FILENAME",
    "PRESENCE_PROFILE_STATE_STEM",
    "SkillPayloadPathError",
    "SkillPayloadTarget",
    "PayloadShortFormDecision",
    "constraint_bucket_skill",
    "decide_payload_short_form",
    "is_skill_control_plane_path",
    "is_skill_owner_state_alias",
    "is_skill_owner_state_read_blocked",
    "is_skill_owner_state_target",
    "is_skill_payload_control_filename",
    "is_skill_payload_path",
    "resolve_constrained_payload_path",
    "resolve_skill_payload_target",
    "synthesize_payload_constraint",
    "cross_skill_redirect_error",
]
