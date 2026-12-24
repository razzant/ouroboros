"""Skill sources: the owner's list of places skills are discovered, installed and updated from.

One owner-editable settings key, ``OUROBOROS_SKILL_SOURCES`` (a JSON list), names every source with a
trust choice: ``trusted`` installs without review, ``review`` reviews each skill. While the key is absent
the list is DERIVED from the older settings and never written: the built-in skills, the public hub as two
rows over one repository (its maintainer's Official endorsements and the community entries), ClawHub and
the optional local folder. List edits materialize it. My folder follows ``OUROBOROS_SKILLS_REPO_PATH``;
its name is saved separately. Trust stays with the folder, not the id. Removal clears both settings.
Trust changes leave existing install records intact. Adding a source is
an owner act (the UI, or Ouroboros on the owner's instruction, or Cyber Pro); this module only validates
and persists the list. An enterprise build ships its own list as settings data; a row it marks
``managed: true`` keeps the mark through edits, so the Sources page can say who set it. The mark locks
nothing, and the source changes made from the Sources page or by Ouroboros never set it. A build may
also offer ``OUROBOROS_SKILL_SOURCE_SUGGESTIONS``: addresses the owner can choose in Add source. A
suggestion connects nothing and carries no trust; the open-source build offers none.

A repository row reads one view of its repository: a revision (``ref``, a branch or tag; or a pinned
``commit``; neither follows the default branch) and a folder (``path``; '' is the top folder). Install
records name that view, so two views of one repository stay two sources.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import stat
import urllib.parse
from typing import Any, Callable, Collection, Dict, List, Optional

log = logging.getLogger(__name__)

SOURCES_SETTING = "OUROBOROS_SKILL_SOURCES"
SUGGESTIONS_SETTING = "OUROBOROS_SKILL_SOURCE_SUGGESTIONS"
FOLDER_SETTING = "OUROBOROS_SKILLS_REPO_PATH"
FOLDER_NAME_SETTING = "OUROBOROS_SKILLS_REPO_NAME"
# Where a repository keeps skills by a shared convention, beside the folders the ordinary walk finds.
STANDARD_SKILL_FOLDERS = (".agents/skills",)
KINDS = ("builtin", "hub", "git", "local", "registry")
TRUSTS = ("trusted", "review")
PARTS = ("official", "community")
BUILTIN_ID = "builtin"
HUB_OFFICIAL_ID = "ouroboros"
HUB_COMMUNITY_ID = "ouroboros-community"
CLAWHUB_ID = "clawhub"
LOCAL_ID = "my-folder"
RESERVED_IDS = frozenset({BUILTIN_ID, HUB_OFFICIAL_ID, HUB_COMMUNITY_ID, CLAWHUB_ID, LOCAL_ID})
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
# Never a ref name (git check-ref-format), and an option or a refspec in a fetch argument.
_BAD_REF_RE = re.compile(r"^[-+]|\.\.|@\{|[\s:~^?*\[\\\x00-\x1f\x7f]")
_SCP_RE = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:[^\s]+$")
_MAX_SOURCES = 64
WHOLE_LIST_ID = "#list"  # no source can have it: a saved value that is no list, shown and removed as one row
_FIELDS = frozenset({"id", "name", "kind", "trust", "confirmed", "managed", "url", "ref", "commit", "path", "part"})


class SkillSourceError(ValueError):
    """A source row or a requested source change is invalid; the message is owner-facing."""


def repo_from_catalog_url(url: str) -> tuple[str, str]:
    """``(repository URL, branch)`` behind a hub catalog URL.

    ``https://raw.githubusercontent.com/<owner>/<repo>/<branch>/catalog.json`` is the shape every
    released version configured; any other value is taken as a repository URL as it is.
    """
    text = str(url or "").strip()
    parsed = urllib.parse.urlparse(text)
    if parsed.hostname == "raw.githubusercontent.com":
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 3:
            return f"https://github.com/{parts[0]}/{parts[1]}", parts[2]
    if text.endswith("/catalog.json"):
        text = text[: -len("/catalog.json")]
    return text, ""


def validate_git_url(url: str) -> str:
    """The URL as given when git may fetch it, or ``SkillSourceError``.

    http(s), ssh (``git@host:path`` or ``ssh://``), ``file://`` and an absolute path on this computer are
    accepted. Credentials never ride in a URL: the host's own git credentials authenticate.
    """
    text = str(url or "").strip()
    if not text or any(ch.isspace() or ord(ch) < 0x20 for ch in text):
        raise SkillSourceError("The repository address is empty or contains spaces.")
    if _SCP_RE.match(text):
        return text
    if pathlib.Path(text).is_absolute():
        return text
    try:
        parsed = urllib.parse.urlparse(text)
    except ValueError as exc:  # an unmatched bracket in the host
        raise SkillSourceError(f"The repository address can't be read: {exc}.") from exc
    if parsed.scheme not in {"https", "ssh", "file", "http"}:
        raise SkillSourceError("Use an http://, https://, ssh:// or file:// repository address, or a folder path.")
    if parsed.password or (parsed.scheme in {"https", "http"} and parsed.username):
        raise SkillSourceError("Remove the credentials from the address; git uses this computer's own sign-in.")
    if parsed.scheme != "file" and not parsed.hostname:
        raise SkillSourceError("The repository address has no host.")
    return text


def repository_owner(url: str) -> str:
    """The account a repository address names (``https://host/<owner>/<repo>``, ``git@host:<owner>/<repo>``),
    or '' for a folder, a ``file://`` address or an address without one."""
    text = str(url or "").strip()
    if _SCP_RE.match(text):
        path = text.split(":", 1)[1]
    else:
        parsed = urllib.parse.urlparse(text)
        path = parsed.path if parsed.scheme in {"https", "http", "ssh"} and parsed.hostname else ""
    parts = [part for part in path.split("/") if part]
    return "/".join(parts[:-1])


def _flag(settings: Dict[str, Any], key: str, default: str) -> bool:
    raw = settings.get(key)
    if raw is None:
        raw = os.environ.get(key, default)
    return str(raw or "").strip().lower() in {"1", "true", "yes", "on"}


def _with_settings_folder(rows: List[Dict[str, Any]], settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Project the configured path and name; only the same origin keeps its stored trust."""
    folder = str(settings.get(FOLDER_SETTING) or "").strip()
    linked = source_by_id(rows, LOCAL_ID)
    if not folder:
        return [row for row in rows if row["id"] != LOCAL_ID]
    name = str(settings.get(FOLDER_NAME_SETTING) or "").strip()[:80] or (linked or {}).get("name", "My folder")
    projected = {"id": LOCAL_ID, "name": name, "kind": "local", "path": str(pathlib.Path(folder).expanduser()),
                 "trust": "review", "confirmed": True}
    if linked is None:
        return [*rows, projected]
    # The saved path is the origin at selection, not another address to resolve today.
    if linked["kind"] == "local" and linked["path"] == _current_folder_origin(projected["path"]):
        projected.update(trust=linked["trust"], confirmed=linked["confirmed"])
    if linked.get("managed") is True:
        projected["managed"] = True
    return [projected if row["id"] == LOCAL_ID else row for row in rows]


def derived_sources(settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The list an install without ``OUROBOROS_SKILL_SOURCES`` behaves as (never written by itself)."""
    from ouroboros.config import SETTINGS_DEFAULTS

    rows: List[Dict[str, Any]] = [{
        "id": BUILTIN_ID, "name": "Built in", "kind": "builtin",
        "trust": "trusted" if _flag(settings, "OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS", "true") else "review",
        "confirmed": True,
    }]
    catalog_url = str(settings.get("OUROBOROS_HUB_CATALOG_URL") or SETTINGS_DEFAULTS["OUROBOROS_HUB_CATALOG_URL"])
    repo, ref = repo_from_catalog_url(catalog_url)
    if repo:  # a raw GitHub catalog address names its branch; a repository address follows its default branch
        hub = {"kind": "hub", "url": repo, **({"ref": ref} if ref else {}), "confirmed": False}
        rows.append({"id": HUB_OFFICIAL_ID, "name": "Ouroboros", "part": "official", "trust": "trusted", **hub})
        rows.append({"id": HUB_COMMUNITY_ID, "name": "Ouroboros Community", "part": "community",
                     "trust": "review", **hub})
    registry = str(settings.get("OUROBOROS_CLAWHUB_REGISTRY_URL") or "").strip()
    rows.append({"id": CLAWHUB_ID, "name": "ClawHub", "kind": "registry",
                 **({"url": registry} if registry else {}), "trust": "review", "confirmed": True})
    return _with_settings_folder(rows, settings)


def _view_folder(path: Any) -> str:
    """One repository-relative spelling, including old records with './' or repeated separators."""
    return "/".join(pathlib.PurePosixPath(str(path or "").strip().strip("/")).parts)


def _checked_view(ref: str, commit: str, path: str, *, where: str = "") -> Dict[str, str]:
    """The ``commit`` (it wins over a ``ref``) or ``ref`` and the ``path`` a repository row stores."""
    ref, commit, path = ref.strip(), commit.strip().lower(), _view_folder(path)
    if commit and not _COMMIT_RE.match(commit):
        raise SkillSourceError(f"{where}commit must be a full 40-character commit id.")
    if ref and _BAD_REF_RE.search(ref):
        raise SkillSourceError(f"{where}{ref!r} is not a branch, tag or commit name.")
    if path and ".." in pathlib.PurePosixPath(path).parts:
        raise SkillSourceError(f"{where}the folder must stay inside the repository.")
    out = {"commit": commit} if commit else ({"ref": ref} if ref else {})
    return {**out, "path": path} if path else out


def view_fields(revision: str = "", subfolder: str = "") -> Dict[str, str]:
    """The row fields of an owner's ``revision`` (a branch, a tag or a full commit id; '' follows the default
    branch) and ``subfolder`` of a repository ('' is its top folder)."""
    revision = str(revision or "").strip()
    commit = revision if _COMMIT_RE.match(revision.lower()) else ""
    return _checked_view("" if commit else revision, commit, str(subfolder or ""))


def source_view(fields: Dict[str, Any]) -> tuple[str, str]:
    """``(revision, folder)`` a repository row or a recorded source names: its pinned commit or ref ('' follows
    the default branch) and its folder ('' is the top one)."""
    return str(fields.get("commit") or fields.get("ref") or ""), _view_folder(fields.get("path"))


def resolved_folder(path: Any) -> str:
    """One absolute spelling of a folder on this computer (``''`` for none); never a key by itself."""
    text = str(path or "")
    if not text.strip():
        return ""
    try:
        return str(pathlib.Path(text).expanduser().resolve())
    except OSError:
        return str(pathlib.Path(text).expanduser())


def _current_folder_origin(path: str) -> str | None:
    """Resolve the current My folder address to an existing directory for a trust decision."""
    try:
        resolved = pathlib.Path(path).resolve(strict=True)
        return str(resolved) if stat.S_ISDIR(resolved.stat().st_mode) else None
    except (OSError, RuntimeError, ValueError):
        return None


def effective_registry_url(override: Any) -> str:
    """The exact base URL the registry's search and browse use for ``override`` (a row's ``url``, else the
    configured one): the same resolution ``marketplace.clawhub`` performs, ``''`` when it would be refused."""
    from ouroboros.marketplace.clawhub import _registry_base_url

    try:
        return _registry_base_url(str(override or "").strip() or None)
    except Exception:
        return ""


def source_key(fields: Dict[str, Any]) -> Optional[str]:
    """The opaque, nonsecret equality key of a source's exact producer origin: a truncated SHA-256 over the
    origin's fields, so the key itself carries no URL, path or slug and two spellings of one origin compare
    equal. A git or hub row keys ``kind`` + address + view (commit/ref, folder) and excludes id, name, part
    and trust, so the Official and Community views of one repository share a key and a refresh (a new fetched
    commit) never changes it. A local row keys its exact resolved folder. The built-in source has one fixed
    key. A registry keys the exact effective base URL its search and browse are called with. ``None`` when the
    origin cannot be named exactly — never a guess."""
    import hashlib

    kind = str(fields.get("kind") or "")
    if kind == "builtin":
        return "builtin"
    if kind == "local":
        folder = resolved_folder(fields.get("path"))
        if not folder:
            return None
        return "local:" + hashlib.sha256(folder.encode("utf-8")).hexdigest()[:32]
    if kind in {"hub", "git"}:
        url = str(fields.get("url") or "")
        if not url:
            return None
        revision, folder = source_view(fields)
        material = "\0".join((kind, url, revision, folder))
        return "git:" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]
    if kind == "registry":
        url = effective_registry_url(fields.get("url"))
        if not url:
            return None
        return "registry:" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]
    return None


def standard_skill_dirs(root: pathlib.Path, taken: Any = (), *, listdir: Any) -> List[pathlib.Path]:
    """The skill folders in ``root``'s ``STANDARD_SKILL_FOLDERS``, without the names in ``taken`` (the ordinary
    walk's finds keep their folders). An absent folder holds none; any other folder is read with ``listdir``, the
    caller's own walk reader, which decides what an unreadable one means."""
    from ouroboros.contracts.skill_manifest import canonical_skill_name

    out: List[pathlib.Path] = []
    for rel in STANDARD_SKILL_FOLDERS:
        folder = pathlib.Path(root, rel)
        try:
            if not stat.S_ISDIR(folder.stat().st_mode):
                continue
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            pass  # present but not stat-able: the reader meets that failure
        out += [p for p in listdir(folder) if ((p / "SKILL.md").is_file() or (p / "skill.json").is_file())
                and canonical_skill_name(p.name) not in taken]
    return out


def normalize_source(row: Any) -> Dict[str, Any]:
    """One validated row with only the known fields, or ``SkillSourceError``."""
    if not isinstance(row, dict):
        raise SkillSourceError("A source must be an object.")
    source_id = str(row.get("id") or "").strip()
    if not _ID_RE.match(source_id):
        raise SkillSourceError(f"Source id {source_id!r} must be lowercase letters, digits, '.', '_' or '-'.")
    kind = str(row.get("kind") or "").strip()
    if kind not in KINDS:
        raise SkillSourceError(f"Source {source_id!r} has an unknown kind {kind!r}.")
    trust = str(row.get("trust") or "").strip()
    if trust not in TRUSTS:
        raise SkillSourceError(f"Source {source_id!r} needs trust 'trusted' or 'review'.")
    out: Dict[str, Any] = {
        "id": source_id, "name": str(row.get("name") or source_id).strip()[:80] or source_id,
        "kind": kind, "trust": trust, "confirmed": row.get("confirmed") is not False,
    }
    if row.get("managed") is True:
        out["managed"] = True
    if kind in {"hub", "git"}:
        out["url"] = validate_git_url(str(row.get("url") or ""))
        out.update(_checked_view(str(row.get("ref") or ""), str(row.get("commit") or ""), str(row.get("path") or ""),
                                 where=f"Source {source_id!r}: "))
        part = str(row.get("part") or "").strip()
        if part:
            if kind != "hub" or part not in PARTS:
                raise SkillSourceError(f"Source {source_id!r}: part is 'official' or 'community' on a hub.")
            out["part"] = part
    elif kind == "local":
        # A saved origin is a filesystem address, not form text; whitespace can name a different folder.
        path = str(row.get("path") or "")
        if not path or not pathlib.Path(path).expanduser().is_absolute():
            raise SkillSourceError(f"Source {source_id!r} needs an absolute folder path.")
        out["path"] = str(pathlib.Path(path).expanduser())
    elif kind == "registry":
        url = str(row.get("url") or "").strip()
        if url:
            out["url"] = url
    return out


def _saved_items(raw: Any) -> Optional[List[Any]]:
    """The saved list exactly as it is stored (JSON text or a list), None while none is saved; ``SkillSourceError``
    when the value is no list."""
    if raw in (None, ""):
        return None
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SkillSourceError(f"{SOURCES_SETTING} is not valid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise SkillSourceError(f"{SOURCES_SETTING} must be a JSON list.")
    if len(data) > _MAX_SOURCES:
        raise SkillSourceError(f"At most {_MAX_SOURCES} sources are supported.")
    return data


def _judged(items: List[Any]) -> List[tuple[Any, str, Optional[Dict[str, Any]], str]]:
    """Each stored item, the id it states, its usable row or None, and then why this version cannot use it. One item's
    fault is its own; an id two items claim names neither, whatever trust either gives."""
    ids = [str(item.get("id") or "").strip() if isinstance(item, dict) else "" for item in items]
    out: List[tuple[Any, str, Optional[Dict[str, Any]], str]] = []
    for item, source_id in zip(items, ids):
        try:
            if source_id and ids.count(source_id) > 1:
                raise SkillSourceError(f"Source id {source_id!r} appears twice.")
            out.append((item, source_id, normalize_source(item), ""))
        except SkillSourceError as exc:
            out.append((item, source_id, None, str(exc)))
    return out


def _saved_address(item: Any) -> str:
    """What names a saved item nobody can use: exactly what it says, so nothing repaired or moved meanwhile, and no other
    item under the same id, is taken for it."""
    return "#" + hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:16]


def load_sources(settings: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The saved or derived list, with My folder projected from the current Settings path.

    Only what my human saved is ever served: an item this version cannot use is left out, with its own trust and
    no other in its place, and a saved value that is no list connects nothing. ``unusable_sources`` says which.
    """
    if settings is None:
        from ouroboros.config import load_settings

        settings = load_settings()
    try:
        items = _saved_items(settings.get(SOURCES_SETTING))
        if items is None:
            return derived_sources(settings)
        judged = _judged(items)
        why = " ".join(reason for *_item, reason in judged if reason)
    except SkillSourceError as exc:
        judged, why = [], str(exc)
    if why:
        log.warning("Saved %s: not all of it is in use. %s", SOURCES_SETTING, why)
    return _with_settings_folder([row for _item, _id, row, _why in judged if row is not None], settings)


def unusable_sources(settings: Dict[str, Any]) -> List[Dict[str, str]]:
    """What of the saved list this version cannot use, each with its reason and the id it states (``saved_id``). It stays
    saved, is used for nothing and is removed by ``id`` (``_saved_address``). A value that is no list is one such row;
    without it the default sources come back."""
    try:
        judged = _judged(_saved_items(settings.get(SOURCES_SETTING)) or [])
    except SkillSourceError as exc:
        return [{"id": WHOLE_LIST_ID, "saved_id": "", "name": "Saved list of sources", "kind": "", "error": str(exc)}]
    said = lambda item, key: str(item.get(key) or "") if isinstance(item, dict) else ""  # noqa: E731
    return [{"id": _saved_address(item), "saved_id": source_id, "kind": said(item, "kind"), "error": why,
             "name": (said(item, "name") or source_id or f"Source {place}")[:80]}
            for place, (item, source_id, row, why) in enumerate(judged, 1) if row is None]


def source_unusable(settings: Dict[str, Any], source_id: str) -> bool:
    """Whether the saved list may say something of ``source_id`` that this version cannot use."""
    return any(row["saved_id"] == source_id or row["id"] == WHOLE_LIST_ID for row in unusable_sources(settings))


def sources_problem(unusable: List[Dict[str, str]]) -> str:
    """The sentence over ``unusable_sources`` for my human; '' when all of the saved list is in use."""
    if unusable and unusable[0]["id"] == WHOLE_LIST_ID:
        return (f"Your saved list of sources can't be read, so none of its sources is connected. Repair {SOURCES_SETTING} in "
                "settings.json, or remove the saved list to start from the default sources.")
    return ("Some saved sources can't be used by this version. They stay in your settings, and the others work."
            if unusable else "")


def source_suggestions(settings: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The build's suggested repositories (``OUROBOROS_SKILL_SOURCE_SUGGESTIONS``, a JSON list of ``{name, url,
    ref|commit, path, about}``), each with ``connected`` when a row already reads that view. An entry that does
    not validate is left out and logged; nothing here connects a source or sets a trust."""
    raw = settings.get(SUGGESTIONS_SETTING)
    try:
        data = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or [])
    except json.JSONDecodeError:
        log.warning("%s is not valid JSON; no source is suggested", SUGGESTIONS_SETTING)
        return []
    out: List[Dict[str, Any]] = []
    for item in (data if isinstance(data, list) else [])[:_MAX_SOURCES]:
        try:
            if not isinstance(item, dict):
                raise SkillSourceError("a suggestion is an object")
            url = validate_git_url(str(item.get("url") or ""))
            fields = _checked_view(str(item.get("ref") or ""), str(item.get("commit") or ""), str(item.get("path") or ""))
        except SkillSourceError:
            log.warning("Skipping a suggested skill source that does not validate: %r", item, exc_info=True)
            continue
        view = source_view(fields)
        out.append({"name": str(item.get("name") or "").strip()[:80] or pathlib.PurePosixPath(url.rstrip("/")).stem,
                    "url": url, **fields, "about": str(item.get("about") or "").strip()[:300],
                    "connected": any(row.get("url") == url and row["kind"] in {"hub", "git"}
                                     and source_view(row) == view for row in rows)})
    return out


def source_by_id(rows: List[Dict[str, Any]], source_id: str) -> Optional[Dict[str, Any]]:
    return next((row for row in rows if row["id"] == str(source_id or "")), None)


def source_token(row: Optional[Dict[str, Any]]) -> str:
    """A starter item's ``source_view`` as the onboarding page holds it: its source's opaque ``source_key`` and
    part (never an address), ``""`` when no source has the item's id. One source changed or replaced under the
    same id changes it."""
    return f"{source_key(row) or '?'}|{row.get('part') or ''}" if row else ""


def moved_source_tokens(ids: Optional[List[str]], shown: Optional[Dict[str, str]],
                        settings: Dict[str, Any]) -> List[str]:
    """The ticked items whose source is no longer the token the page showed (``starter_sources``), read from the
    settings a completion commits: one missing from ``shown`` too, since the page then did not say. ``[]`` when
    the page sent no tokens (an older page; see ``skill_starter.reset_selection_for_completion``)."""
    if shown is None or not ids:
        return []
    rows = load_sources(settings)
    return [item for item in dict.fromkeys(ids)
            if shown.get(item) != source_token(source_by_id(rows, item.partition("/")[0]))]


def _folder_as_saved(row: Dict[str, Any], saved: Optional[Dict[str, Any]], edits: Collection[str]) -> Optional[Dict[str, Any]]:
    """My folder's row as a trust edit stores it: with the origin that trust is for, under the saved name (the shown
    one is a setting of its own). None: withdrawn while the folder is away, and no saved row to withdraw."""
    if (origin := _current_folder_origin(row["path"])) is not None:
        return {**row, "path": origin, "name": (saved or {}).get("name", "My folder")}
    if "trust" in edits and row["trust"] == "review":
        # Withdrawal does not need a new origin and must survive the old folder coming back.
        return {**saved, "trust": "review"} if saved else None
    raise SkillSourceError("My folder could not be resolved to an existing directory. Check its location and try again.")


SourcesChange = Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]


def changed_sources(settings: Dict[str, Any], change: Optional[SourcesChange] = None, *, remove: Optional[str] = None,
                    folder_edits: Collection[str] = ()) -> tuple[List[Dict[str, Any]], str]:
    """``change`` made to the rows in use, or the source ``remove`` taken out (one in use by its id, one nobody can use
    by its ``_saved_address``): the rows in use then, and the list to store as JSON text. Nothing is written.

    Only what was changed moves. Every other item goes back as it was saved, with whatever in it this version does not
    know, and My folder as it is shown is stored for its own trust edit alone. A saved value that is no list refuses."""
    unusable = unusable_sources(settings)
    if unusable and unusable[0]["id"] == WHOLE_LIST_ID:
        if remove == WHOLE_LIST_ID:
            return derived_sources(settings), ""
        raise SkillSourceError(sources_problem(unusable))
    items = _saved_items(settings.get(SOURCES_SETTING))
    before = load_sources(settings)
    saved = _judged([row for row in before if row["id"] != LOCAL_ID] if items is None else items)
    place = next((n for n, (item, _id, row, _why) in enumerate(saved) if row is None and _saved_address(item) == remove), None)
    if place is not None:  # this one alone: a second item under its id then stands by itself, and may be in use again
        del saved[place]
    elif (remove or "").startswith("#"):
        raise SkillSourceError("This saved source has changed since the list was read. Refresh the list and try again.")
    elif remove is not None and remove not in {row["id"] for row in before} | {source_id for _item, source_id, row, _why in saved if row}:
        raise SkillSourceError(f"No source {remove!r}.")
    after = change(before) if change else [row for row in before if row["id"] != remove]
    gone = {row["id"] for row in before} - {row["id"] for row in after} | {remove}
    moved = {row["id"]: row for row in after if (row != source_by_id(before, row["id"]) if row["id"] != LOCAL_ID
                                                 else not {"trust", "confirmed"}.isdisjoint(folder_edits))}
    stored: List[Any] = []
    for item, source_id, row, _why in saved:
        if source_id in gone:
            continue
        if (new := moved.pop(source_id, None)) is None:
            stored.append(row if items is None else item)
            continue
        if row is None and source_id not in RESERVED_IDS:
            raise SkillSourceError(f"{source_id!r} is the id of a saved source that can't be used; remove that one or choose another name.")
        if source_id == LOCAL_ID:
            new = _folder_as_saved(new, row, folder_edits) or row
        if new:  # connected again under its fixed id, a source takes the place of whatever nobody could use there
            gone.add(source_id)
            stored.append({**{key: value for key, value in item.items() if key not in _FIELDS and row}, **new})
    for source_id, new in moved.items():
        if new := _folder_as_saved(new, None, folder_edits) if source_id == LOCAL_ID else new:
            stored.append(new)
    if len(stored) > _MAX_SOURCES:
        raise SkillSourceError(f"At most {_MAX_SOURCES} sources are supported.")
    text = json.dumps(stored, ensure_ascii=False, separators=(",", ":"))
    return after if place is None else load_sources({**settings, SOURCES_SETTING: text}), text


def change_sources(change: Optional[SourcesChange] = None, *, remove: Optional[str] = None,
                   folder_edits: Collection[str] = ()) -> List[Dict[str, Any]]:
    """Save one change of the sources (``changed_sources``), made on the list as it is inside the settings lock, so it
    undoes nobody's. My folder's name is a setting of its own; removing My folder clears that and its path."""
    from ouroboros.config import apply_settings_to_env, load_settings
    from ouroboros.gateway.owner_settings import (
        _owner_update_settings,
        fields_on_saved_document,
        settings_document_digest,
        settings_document_mutation,
    )

    with settings_document_mutation():
        digest = settings_document_digest()
        rows, text = changed_sources(load_settings(strict=True), change, remove=remove, folder_edits=folder_edits)
        fields: Dict[str, Any] = {FOLDER_SETTING: "", FOLDER_NAME_SETTING: ""} if remove == LOCAL_ID else {}
        if "name" in folder_edits:
            fields[FOLDER_NAME_SETTING] = source_by_id(rows, LOCAL_ID)["name"]
        if set(folder_edits) != {"name"}:
            fields[SOURCES_SETTING] = text
        _owner_update_settings(fields_on_saved_document(fields), expected_digest=digest)
        apply_settings_to_env(fields, keys=fields)
    return rows


def _new_id(rows: List[Dict[str, Any]], name: str) -> str:
    base = re.sub(r"[^a-z0-9._-]+", "-", str(name or "").strip().lower()).strip("-._")[:48] or "source"
    taken = {row["id"] for row in rows} | set(RESERVED_IDS)
    candidate, index = base, 2
    while candidate in taken or not _ID_RE.match(candidate):
        candidate, index = f"{base}-{index}"[:64], index + 1
    return candidate


def with_added_source(rows: List[Dict[str, Any]], *, kind: str, url: str = "", path: str = "",
                      name: str, trust: str, revision: str = "",
                      subfolder: str = "") -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Add a source; reconnecting the default public hub restores its two views. Nothing is written.

    A repository is read at ``revision`` from ``subfolder`` (``view_fields``); another view of a connected
    repository is another source. A folder on this computer is read as it is."""
    if kind in {"hub", "git"}:
        location: Dict[str, Any] = {"url": url, **view_fields(revision, subfolder)}
    elif str(revision or "").strip() or str(subfolder or "").strip():
        raise SkillSourceError("A folder on this computer is read as it is: leave the revision and subfolder empty.")
    else:
        location = {"path": path}
    view = source_view(location)
    for row in rows:
        if kind in {"hub", "git"} and row.get("url") == url and not row.get("part") and source_view(row) == view:
            raise SkillSourceError(f"{row['name']} already reads this repository"
                                   f"{' at the same revision and folder' if any(view) else ''}.")
        if kind == "local" and row.get("path") == str(pathlib.Path(path).expanduser()):
            raise SkillSourceError(f"{row['name']} already reads this folder.")
    public = [r for r in derived_sources({}) if r["kind"] == "hub"]
    if (kind == "hub" and public and url.rstrip("/").removesuffix(".git") == public[0]["url"]
            and view in {("", ""), source_view(public[0])}):
        missing = [normalize_source(r) for r in public if not source_by_id(rows, r["id"])]
        if missing:
            return [*rows, *missing], missing[0]
        raise SkillSourceError("The public hub is already connected.")
    row = normalize_source({"id": _new_id(rows, name), "name": name, "kind": kind, "trust": trust,
                            "confirmed": True, **location})
    return [*rows, row], row


def with_changed_source(rows: List[Dict[str, Any]], source_id: str, *, name: Any = None,
                        trust: Any = None, confirmed: Any = None) -> List[Dict[str, Any]]:
    """``rows`` with one row renamed, re-trusted or confirmed. Nothing is written."""
    if source_by_id(rows, source_id) is None:
        raise SkillSourceError(f"No source {source_id!r}.")
    out = []
    for row in rows:
        if row["id"] == source_id:
            row = dict(row)
            if name is not None:
                row["name"] = str(name).strip()[:80] or row["name"]
            if trust is not None:
                row["trust"] = str(trust)
            if confirmed is not None:
                row["confirmed"] = bool(confirmed)
            row = normalize_source(row)
        out.append(row)
    return out


__all__ = [
    "BUILTIN_ID", "CLAWHUB_ID", "HUB_COMMUNITY_ID", "HUB_OFFICIAL_ID", "KINDS", "LOCAL_ID", "SOURCES_SETTING",
    "STANDARD_SKILL_FOLDERS", "SUGGESTIONS_SETTING", "SkillSourceError", "TRUSTS", "derived_sources", "load_sources",
    "normalize_source", "repo_from_catalog_url", "repository_owner", "resolved_folder", "change_sources", "changed_sources",
    "moved_source_tokens", "source_by_id", "source_key", "source_suggestions", "source_token", "source_unusable",
    "source_view", "sources_problem", "unusable_sources", "WHOLE_LIST_ID",
    "standard_skill_dirs", "effective_registry_url",
    "validate_git_url", "view_fields", "with_added_source", "with_changed_source",
]
