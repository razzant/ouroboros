"""Terminal room choice, from the server's Projects and (only for our installation) the caller's folder.

The verified local HTTP transport already used by program notes carries both the question which Project holds a local
folder and any subsequent grant of that folder. The general session transport can carry neither: a user-supplied
URL, proxy or redirect must not receive the path. The app's inner CLI may not know the caller's actual folder at all.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Protocol
from urllib.parse import urlencode

from ouroboros.cli_interactive_wire import (
    TERMINAL_UNSAFE,
    WireError,
    WrongProfile,
    detachable_io,
    detachable_write,
    endpoint,
    installed_owner_client,
)

if TYPE_CHECKING:
    from ouroboros.cli_interactive_view import PromptContext

MAIN_CHAT_ID = 1
PICK_LIMIT = 30
PROJECT_PAGE = "/api/projects/page"
RESOLVE_FOLDER = "/api/projects/resolve-folder"


def safe_text(value: Any) -> str:
    """Render one label/path/error on one terminal line, without terminal commands or direction overrides."""
    return TERMINAL_UNSAFE.sub(lambda m: ascii(m[0])[1:-1], str(value))


@dataclass(frozen=True)
class Room:
    chat_id: int = MAIN_CHAT_ID
    project_id: str = ""
    name: str = "Main"
    root: str = ""
    routing_generation: int | None = None

    @property
    def title(self) -> str:
        return f"Project {self.name}" if self.project_id else "Main"


@dataclass(frozen=True)
class Option:
    label: str
    room: Room | None = None
    attach: tuple[str, str] | None = None
    pick: bool = False
    name_first: bool = False


@dataclass(frozen=True)
class Placement:
    room: Room | None = None
    note: str = ""
    options: tuple[Option, ...] = ()
    profile: str | None = None  # the data profile that answered about the folder, "" if it named none; None: no answer
    binding: dict | None = None  # the verified local process that offered Create, even on an unscoped gateway


class ProjectReselect(WireError):
    """Reading history again cannot repair this room's selected Project binding."""


def room_of(row: Any) -> Room:
    """A Project reply names a Project chat; a malformed reply must not route the next message into Main."""
    from ouroboros.project_facts import explicit_project_id_ok

    if not isinstance(row, dict):
        raise ValueError("the response did not name a Project")
    chat, pid, root = row.get("chat_id"), row.get("id"), row.get("working_dir", "")
    if (type(chat) is not int or chat <= MAIN_CHAT_ID or not isinstance(pid, str)
            or not explicit_project_id_ok(pid) or not isinstance(root, str) or "\x00" in root):
        raise ValueError("the response did not identify a usable Project room")
    generation = row.get("routing_generation")
    return Room(chat, pid, str(row.get("name") or pid), root, generation if type(generation) is int else None)


async def check_project(gateway: Any, selected: Room, *, profile_scope: str | None = None) -> tuple[Room, str]:
    """Check the selected room before reading its history or sending a message."""
    project = await gateway.call("GET", "/api/projects?" + urlencode({"id": selected.project_id}))
    profile = _profile_of(project, profile_scope)
    rows = project.get("projects")
    if not isinstance(rows, list):
        raise WireError("The server did not return a Project list.")
    if (len(rows) != 1 or not isinstance(rows[0], dict) or rows[0].get("id") != selected.project_id
            or rows[0].get("chat_id") != selected.chat_id or rows[0].get("lifecycle", "active") != "active"
            or rows[0].get("closed") or not isinstance(rows[0].get("working_dir"), str)):
        raise ProjectReselect("The selected Project and folder could not be confirmed.")
    room = room_of(rows[0])
    if (room.root != selected.root or (selected.routing_generation is not None
                                       and room.routing_generation != selected.routing_generation)):
        raise ProjectReselect("The Project's working folder changed.")
    return room, profile


def local_owner_client(base_url: str, *, allow_localhost: bool = False) -> Any:
    """Return the addressed installation's direct owner client, or None without evidence.

    Do not use ``serves_data_root`` here: its legacy record and inferred port are not evidence that the HTTP
    origin used this binding. The verified client uses neither redirects nor proxies, and checks the accepted
    connection's recorded process on Windows. Source scripting can select the verified numeric client for
    `localhost` at the same port, without resolving that name. Interactive folder grants still require literal IPv4.
    """
    from ouroboros import cli_local_http
    from ouroboros.cli import ConnectionCLIError

    try:
        url = endpoint(base_url)
        literal = url.hostname == cli_local_http.LOOPBACK
        if url.scheme != "http" or url.port is None or not (literal or (allow_localhost and url.hostname == "localhost")):
            return None
        client = installed_owner_client()
    except (ConnectionCLIError, ValueError):
        return None
    return client if client.binding["port"] == url.port else None


def installed_url() -> str:
    from ouroboros.cli import ConnectionCLIError

    try:
        return installed_owner_client().base_url
    except ConnectionCLIError:
        return ""


def named_url(args: Any) -> str:
    return args.url or os.environ.get("OUROBOROS_URL", "").strip()


def session_endpoint(args: Any) -> tuple[str, bool, str | None]:
    """Select an origin without starting anything. The third field is a cold start: its named origin or ''."""
    from ouroboros import cli

    named = named_url(args).rstrip("/")
    start = getattr(args, "start", False)
    if named:
        target = endpoint(named)
        if start and (target.scheme != "http" or target.hostname != cli.DEFAULT_HOST or target.port is None):
            raise cli.CLIError("--start is for this local installation; omit --url and OUROBOROS_URL to start it.")
        if not start:
            return named, local_owner_client(named) is not None, None
    running = installed_url()
    if running and (not named or endpoint(named).port == endpoint(running).port):
        return named or running, True, None
    if not start:
        raise cli.ConnectionCLIError("Could not verify this installation's local server. Open the app or run "
                                     "`ouroboros interactive --start`. To choose another server, pass --url.")
    hint = cli._default_base_url(installation=True)
    if named and (running or named != hint):
        raise cli.CLIError("--start cannot start a different installation; omit --url and OUROBOROS_URL.")
    return named or hint, True, named  # the hint is only for launching; a connection needs the binding


def open_projects(client: Any, *, profile_scope: str | None = None) -> tuple[list[dict], list[dict], bool, str]:
    """Open and closed Projects from one list; an unreadable active identity leaves absence unproved."""
    answer = client.request("GET", "/api/projects?all=1")
    if not isinstance(answer, dict) or answer.get("error") or not isinstance(answer.get("projects"), list):
        raise ValueError("the server did not return its Projects list")
    profile = _profile_of(answer, profile_scope)
    rows, closed, complete = [], [], answer.get("complete") is True
    for row in answer["projects"]:
        if not isinstance(row, dict) or row.get("lifecycle", "active") not in ("active", "deleting"):
            complete = False
        elif row.get("lifecycle", "active") == "active":
            try:
                room_of(row)
            except ValueError:
                complete = False
            else:
                (closed if row.get("closed") else rows).append(row)
    return rows, closed, complete, profile


def _same_folder(left: str, right: str) -> bool:
    try:
        return os.path.samefile(left, right)
    except OSError:
        return os.path.normcase(os.path.realpath(left)) == os.path.normcase(os.path.realpath(right))


def _parents(folder: str) -> tuple[pathlib.Path, ...]:
    here = pathlib.Path(os.path.realpath(folder))
    return here, *here.parents


def nested_checkout(folder: str, project_root: str) -> bool:
    """A worktree (including a `.git` file) inside another Project's folder needs an explicit choice."""
    for path in _parents(folder):
        if _same_folder(str(path), project_root):
            return False
        if os.path.lexists(path / ".git"):
            break
    return True


def attach_folder(folder: str) -> str:
    """Use Git's worktree root, never the shared Git directory of a linked worktree."""
    from ouroboros.desktop_media import host_environment
    from ouroboros.git_selection import select_git, selected_git
    from ouroboros.platform_layer import BUNDLE_DIR_ENV, IS_LINUX, common_tool_directories, subprocess_hidden_kwargs

    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    host = host_environment if IS_LINUX else dict
    try:
        # The packaged CLI supplies its selection. Source callers select in this copy of the environment,
        # before entering the checkout, so Windows cannot resolve a bare executable there.
        if not pathlib.Path(selected_git(env)).is_absolute():
            select_git(env.get(BUNDLE_DIR_ENV), env, extra_dirs=common_tool_directories(env.get("PATH", "")),
                       host=host, run=subprocess.run)
        git = selected_git(env)
        if pathlib.Path(git).is_absolute():
            done = subprocess.run([git, "rev-parse", "--show-toplevel"], cwd=folder, env=host(env),
                                  capture_output=True, timeout=5, **subprocess_hidden_kwargs())
            top = os.fsdecode(done.stdout.removesuffix(b"\n").removesuffix(b"\r")) if done.returncode == 0 else ""
            if os.path.isabs(top) and any(_same_folder(top, str(path)) for path in _parents(folder)):
                return os.path.realpath(top)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    # Keep the checkout boundary even if Git couldn't read its metadata. The gateway still validates the path.
    return next((str(path) for path in _parents(folder) if os.path.lexists(path / ".git")), folder)


def _wire_path(path: str) -> bool:
    try:
        encoded = path.encode("utf-8")
        return os.name != "posix" or os.fsencode(path) == encoded
    except UnicodeError:
        return False


def _attach_options(folder: str) -> tuple[Option, ...]:
    root = attach_folder(folder)
    # The write endpoint refuses padded paths, and the JSON wire is UTF-8. Never offer a different folder.
    if root != root.strip() or not _wire_path(root):
        return ()
    from ouroboros.projects_registry import PROJECT_NAME_MAX

    name = (os.path.basename(root).strip() or "Folder")[:PROJECT_NAME_MAX].rstrip()
    return (Option(f'Create Project "{name}" in {root} (allows Ouroboros to read and change files there)',
                   attach=(name, root)),)


MAIN_OPTION = Option("Talk in Main without attaching this folder", room=Room())
PICK_OPTION = Option("Open another Project", pick=True)
ROOM_OPTIONS = (Option("Main", room=Room()), PICK_OPTION)  # no folder is in question


def _room_label(room: Room) -> str:
    return f"{room.title} [{room.project_id}] · {room.root or '(no folder)'}"


def _missing_post(client: Any, refusal: Exception, path: str) -> bool:
    """Whether this gateway is an older one: it finished a 404/405, and its own published contract, read whole, has no
    such operation. A broken exchange proves neither, whatever status it carries."""
    from ouroboros.cli import StreamInterruptedCLIError

    status = refusal.status if isinstance(refusal, WireError) else getattr(refusal, "status_code", None)
    if status not in (404, 405) or isinstance(refusal, StreamInterruptedCLIError) or isinstance(
            refusal.__cause__, StreamInterruptedCLIError):
        return False
    doc = client.request("GET", "/api/contract")
    routes = doc.get("http") if isinstance(doc, dict) else None
    if (not isinstance(routes, list) or doc.get("error") or not isinstance(doc.get("abi_version"), str)
            or not doc["abi_version"] or not all(isinstance(row, dict) and isinstance(row.get("method"), str)
            and isinstance(row.get("path"), str) for row in routes)):
        raise ValueError("the server did not confirm which operations it has")
    served = {(row["method"], row["path"]) for row in routes}
    if ("GET", "/api/projects") not in served:
        raise ValueError("the server did not confirm which operations it has")
    return ("POST", path) not in served


def _checked_match(match: Any, folder: str) -> tuple[str, list[Room]]:
    """The server's match, taken whole or not at all: as many rooms as its word means, each at this folder or above it.

    The paths are compared here again, because only this process knows the folder it really stands in."""
    from ouroboros.project_folders import nearest_folder

    status, rows = (match.get("status"), match.get("candidates")) if isinstance(match, dict) else (None, None)
    if not isinstance(rows, list):
        raise ValueError("the server's answer is incomplete")
    rooms = []
    for row in rows:
        room = room_of(row)
        if (not isinstance(row.get("name"), str) or room.routing_generation is None or room.routing_generation < 0
                or not pathlib.PurePath(room.root).is_absolute()):
            raise ValueError("the server's answer does not describe this folder")
        rooms.append(room)
    expected, matches = nearest_folder(rows, folder)
    if (status != expected or len(matches) != len(rows) or len({r.chat_id for r in rooms}) != len(rows)
            or len({r.project_id for r in rooms}) != len(rows)):
        raise ValueError("the server's answer does not describe this folder")
    return status, rooms


def _profile_of(answer: dict[str, Any], expected: str | None = None) -> str:
    profile = answer.get("profile_scope", "")
    if not isinstance(profile, str):
        raise ValueError("the server's answer is incomplete")
    if expected is not None and profile != expected:
        raise WrongProfile("The data profile has changed. Reopen the terminal.")
    return profile


def _match_in_list(local: Any, folder: str) -> tuple[str, list[Room], list[Room], str]:
    """An older gateway publishes no resolver: match its whole list here, keeping each room's own row."""
    from ouroboros.project_folders import nearest_folder

    rows, closed, complete, profile = open_projects(local)
    if not complete:
        raise ValueError("the Projects list is incomplete")

    status, found = nearest_folder(rows, folder)
    previous = nearest_folder(closed, folder)[1] if status == "no_match" else []
    return status, list(map(room_of, found)), list(map(room_of, previous)), profile


def _match_folder(local: Any, folder: str) -> tuple[str, list[Room], list[Room], str]:
    """The open Projects that hold this folder, else the closed ones, and the data profile that answered.

    Anything short of one complete answer raises: an unknown folder opens no room and is offered no new one."""
    from ouroboros.cli import CLIError

    try:
        answer = local.request("POST", RESOLVE_FOLDER, {"path": folder})
    except CLIError as exc:
        if not _missing_post(local, exc, RESOLVE_FOLDER):
            raise
        return _match_in_list(local, folder)
    if not isinstance(answer, dict) or answer.get("error") or answer.get("complete") is not True:
        raise ValueError("the server's answer is incomplete")
    status, rooms = _checked_match(answer.get("found"), folder)
    closed_match = answer.get("closed_match", "absent")
    if status != "no_match" and closed_match is not None:
        raise ValueError("the server's answer is incomplete")
    closed = _checked_match(closed_match, folder)[1] if status == "no_match" else []
    return status, rooms, closed, _profile_of(answer)


def _same_owner(base_url: str, binding: dict | None) -> Any:
    """Check the offering installation again after connecting, before disclosing a folder."""
    local = local_owner_client(base_url)
    if binding is None or local is None or local.binding != binding:
        raise WrongProfile("The local server changed. No folder was sent. Reopen the terminal.")
    return local


def place(client: Any, folder: str) -> Placement:
    """Resolve the caller's folder; without adequate evidence, put the choice before the first send."""
    if not folder:
        return Placement(note="Choose where to talk.", options=ROOM_OPTIONS)
    others = (MAIN_OPTION, PICK_OPTION)
    local = local_owner_client(client.base_url)
    if local is None:
        return Placement(note="This terminal's folder is not available to the selected installation.", options=others)
    try:
        binding = deepcopy(local.binding)
        if not os.path.isabs(folder) or not os.path.isdir(folder):
            return Placement(note="This terminal's folder could not be read.", options=others)
        local.before_send = lambda: _same_owner(client.base_url, binding)
        if not _wire_path(folder):
            # An undecodable POSIX component cannot cross the JSON wire. A nearer room might still
            # exist through an alias, so offer the parent's rooms explicitly and grant nothing.
            parent = next(str(path) for path in _parents(folder) if _wire_path(str(path)))
            _, rooms, _, profile = _match_folder(local, parent)
            choices = tuple(Option(f"Open {_room_label(room)}", room=room) for room in rooms)
            return Placement(note=f"Only the parent folder {parent} could be checked.",
                             options=choices + others, profile=profile)
        status, rooms, closed, profile = _match_folder(local, folder)
    except Exception as exc:
        return Placement(note=f"This folder's Project is unknown: {reason(exc)}", options=others)
    offer = _offer(folder, others, status, rooms, closed)
    return replace(offer, profile=profile, binding=binding if any(opt.attach for opt in offer.options) else None)


def _offer(folder: str, others: tuple[Option, ...], status: str, rooms: list[Room], closed: list[Room]) -> Placement:
    if status == "ambiguous":
        return Placement(note=f"Several Projects match {folder}.",
                         options=tuple(Option(f"Open {_room_label(room)}", room=room) for room in rooms) + others)
    if status == "no_match":
        if closed:
            label = f'Project "{closed[0].name}" is closed' if len(closed) == 1 else "Several closed Projects match"
            note = f"{label}. Find the history in the app. A message there reopens the Project for /room."
            return _offer_attach(folder, note, others, prefer_existing=True)
        return _offer_attach(folder, f"No open Project matches {folder}.", others)
    [room] = rooms
    if status == "ancestor" and nested_checkout(folder, room.root):
        return _offer_attach(folder, f"{folder} is a separate checkout under {room.root}.",
                             (Option(f"Open {_room_label(room)}", room=room), *others))
    return Placement(room=room)


def _offer_attach(folder: str, note: str, others: tuple[Option, ...], *, prefer_existing: bool = False) -> Placement:
    attach = _attach_options(folder)
    if not attach:
        return Placement(note=note + " Its path cannot be attached exactly.", options=others)
    custom = Option("Create with a different name (allows Ouroboros to read and change files there)",
                    attach=attach[0].attach, name_first=True)
    options = others + attach if prefer_existing else attach + others
    return Placement(note=note, options=options + (custom,))


def reason(exc: BaseException) -> str:
    """The server's answer to a refusal, or the error's own words, safe to show in the terminal."""
    payload = getattr(exc, "payload", None)
    detail = payload.get("error") if isinstance(payload, dict) else None
    return safe_text((detail.strip() if isinstance(detail, str) else "") or str(exc) or type(exc).__name__)


def attach(client: Any, name: str, folder: str, binding: dict | None, check_connection: Callable[[], None],
           before_send: Callable[[], None]) -> Room:
    def handoff() -> None:
        _same_owner(client.base_url, binding)
        check_connection()
        before_send()  # let cancellation win until both checks finish

    local = _same_owner(client.base_url, binding)
    local.before_send = handoff
    answer = local.request("POST", "/api/projects", {"name": name, "path": folder})  # no Git initialization
    room = room_of(answer.get("project") if isinstance(answer, dict) else None)
    if not room.root or not _same_folder(room.root, folder):
        raise ValueError("The response did not confirm this folder. Check the Projects list before sending.")
    return room


class Ask(Protocol):
    async def __call__(self, prompt: str, /, *, context: PromptContext = ()) -> str | None: ...


async def _choose_attachment(client: Any, option: Option, placement: Placement, ask: Ask, say: Callable[[str], None],
                             same_profile: Callable[[], Awaitable[None]],
                             check_connection: Callable[[], None]) -> Room | None:
    from ouroboros.cli import CLIError
    from ouroboros.projects_registry import PROJECT_NAME_MAX

    assert option.attach is not None
    name, folder = option.attach
    name_first = option.name_first
    while True:
        if name_first:
            replacement = ((await ask(f"New Project name for {safe_text(folder)} (Esc goes back): ")) or "").strip()
            if not replacement:
                return None
            if len(replacement) > PROJECT_NAME_MAX:
                say(f"Use a name of at most {PROJECT_NAME_MAX} characters.")
                continue
            # Only the server knows whether a room still carries this name.
            name = replacement
        await same_profile()
        try:
            return await detachable_write(
                lambda check: attach(client, name, folder, placement.binding, check_connection, check),
                lambda: say("Project creation unconfirmed. Check Projects before trying again."))
        except CLIError as exc:
            payload = getattr(exc, "payload", None)
            if (getattr(exc, "status_code", None) != 409 or not isinstance(payload, dict)
                    or payload.get("error_code") != "project_exists"):
                raise
            say(reason(exc))
            name_first = True


def _selection(answer: str, count: int) -> int | None:
    digits = answer.strip()
    if digits.isascii() and digits.isdecimal() and len(digits) <= len(str(count)):
        index = int(digits)
        if 1 <= index <= count:
            return index - 1
    return None


@dataclass(frozen=True)
class _ProjectPage:
    rooms: list[Room]
    complete: bool
    next_key: str | None
    total: int | None
    profile: str

    def context(self, start: int, previous: bool) -> PromptContext:
        lines = [(f"  {index:>2}  {safe_text(_room_label(room))}", "") for index, room in enumerate(self.rooms, 1)]
        if previous or self.next_key is not None:
            count = f"{start + 1}–{start + len(self.rooms)}" if self.rooms else "No open Projects on this page"
            if self.rooms and self.total is not None:
                count += f" of {self.total}"
            back = " · < previous" if previous else ""
            more = " · > next" if self.next_key is not None else ""
            lines.append((f"  {count}{back}{more}", ""))
        return tuple(lines)


def _matches(room: Room, needle: str) -> bool:
    return needle in room.name.casefold() or needle in room.project_id.casefold()


def _legacy_choices(client: Any, profile_scope: str | None) -> tuple[list[Room], bool, str]:
    rows, _, complete, profile = open_projects(client, profile_scope=profile_scope)
    return list(map(room_of, rows)), complete, profile


def _project_page(client: Any, query: str, after: str | None, profile_scope: str | None) -> _ProjectPage:
    body: dict[str, Any] = {"mode": "cli", "limit": PICK_LIMIT}
    if query:
        body["query"] = query
    if after is not None:
        body["after"] = after
    reply = client.request("POST", PROJECT_PAGE, body)
    if (not isinstance(reply, dict) or not isinstance(reply.get("projects"), list)
            or len(reply["projects"]) > PICK_LIMIT or reply.get("basis") not in ("message", "activity")
            or not {"next_key", "total", "remaining", "catalog_revision"} <= reply.keys()
            or type(reply.get("complete")) is not bool or reply.get("error")):
        raise ValueError("The server did not return a Projects page.")
    profile = _profile_of(reply, profile_scope)
    key, revision = reply["next_key"], reply["catalog_revision"]
    if ((key is not None and (not isinstance(key, str) or not key or key == after))
            or (revision is not None and not isinstance(revision, str))
            or any(n is not None and (type(n) is not int or n < 0) for n in (reply["total"], reply["remaining"]))):
        raise ValueError("The server returned an invalid Projects page.")
    needle, rooms = query.casefold(), []
    for row in reply["projects"]:
        if isinstance(row, dict) and ("closed" in row or row.get("lifecycle") in ("deleting", "tombstoned")):
            continue
        room = room_of(row)
        if (row.get("lifecycle") != "active" or not isinstance(row.get("working_dir"), str)
                or not isinstance(row.get("name"), str) or room.routing_generation is None or room.routing_generation < 0):
            raise ValueError("The server did not identify an open Project and its folder.")
        if not _matches(room, needle):
            raise ValueError("The server returned a Project outside the search.")
        rooms.append(room)
    complete = reply["complete"]
    return _ProjectPage(rooms, complete, key, reply["total"] if complete else None, profile)


async def pick_project(client: Any, ask: Ask, say: Callable[[str], None], *, profile_scope: str | None = None,
                       match_profile: Callable[[dict], Awaitable[None]] | None = None) -> Room | None:
    """Keep only the displayed choices and a way back to each earlier page of this search."""
    query = ""
    pages: list[tuple[str | None, int]] = [(None, 0)]
    page: _ProjectPage | None = None
    legacy: list[Room] | None = None
    while True:
        after, start = pages[-1]
        if legacy is None:
            try:
                # A read even though the search text travels in a POST body.
                page = await detachable_io(_project_page, client, query, after, profile_scope)
            except WireError as exc:
                # Only the first probe may discover an older gateway, even on a scoped connection.
                if page is None and exc.status in (404, 405) and await detachable_io(
                        _missing_post, client, exc, PROJECT_PAGE):
                    legacy, complete, profile = await detachable_io(_legacy_choices, client, profile_scope)
                    shown = legacy
                    continue
                if exc.status != 409 or exc.payload.get("error_code") != "project_catalog_changed":
                    raise
                say("Projects changed. Starting again on the first page.")
                del pages[1:]
                start = 0
                page = await detachable_io(_project_page, client, query, None, profile_scope)
        else:
            end = start + PICK_LIMIT
            page = _ProjectPage(shown[start:end], complete, str(end) if end < len(shown) else None,
                                len(shown) if complete else None, profile)

        # /room and an explicit remote connection may have no initial folder answer. Pin even an unscoped page.
        profile_scope = page.profile
        if match_profile is not None:
            await match_profile({"profile_scope": profile_scope})
        previous, following = len(pages) > 1, page.next_key is not None
        if not page.complete:
            say("The Projects list is incomplete. Some rooms may be missing.")
        if not page.rooms and not previous and not following:
            if not query:
                if page.complete:
                    say("There are no open Projects.")
                return None
            say("No Project matches." if page.complete else "No returned Project matches.")
        context = page.context(start, previous)
        remote_search = legacy is None and getattr(client, "local", False) is not True
        hint = "search on server, " if remote_search else ""
        while True:
            answer = ((await ask(f"Project number, name or id ({hint}Esc goes back): ", context=context)) or "").strip()
            if not answer:
                return None
            if remote_search and ("/" in answer or "\\" in answer):
                # A pasted path used to stay in the terminal. Names can contain either separator too.
                confirm = await ask("Send this text to the server as a Project search? [y/N] ",
                                    context=((safe_text(answer), ""),))
                if (confirm or "").strip().casefold() not in {"y", "yes"}:
                    continue
            if match_profile is not None:  # the socket may have changed while the prompt was open
                await match_profile({"profile_scope": profile_scope})
            if (index := _selection(answer, len(page.rooms))) is not None:
                return page.rooms[index]
            if answer == ">":
                if not following:
                    continue
                pages.append((page.next_key, start + len(page.rooms)))
            elif answer == "<":
                if not previous:
                    continue
                pages.pop()
            else:
                if legacy is not None:
                    needle = answer.casefold()
                    shown = [room for room in legacy if _matches(room, needle)]
                query = answer
                del pages[1:]
            break


async def choose(client: Any, placement: Placement, ask: Ask, say: Callable[[str], None],
                 match_profile: Callable[[dict], Awaitable[None]], check_connection: Callable[[], None]) -> Room | None:
    """Accept one explicit choice, or leave without sending.

    An answer about the folder counts only on the data profile the session's socket proves (``match_profile``, which
    raises otherwise): before a room opens or is offered, and again before the folder is granted to a new Project.
    The session itself checks the chosen room as it opens."""

    async def same_profile() -> None:
        if placement.profile is not None:
            await match_profile({"profile_scope": placement.profile})

    async def ask_here(prompt: str, *, context: PromptContext = ()) -> str | None:
        check_connection()
        answer = await ask(prompt, context=context)
        check_connection()
        return answer

    await same_profile()
    if placement.room is not None:
        return placement.room
    note = ((safe_text(placement.note), ""),) if placement.note else ()
    if not placement.options and placement.note:
        say(safe_text(placement.note))
    options = placement.options
    while options:
        context = (*note, *((f"  {index}  {safe_text(option.label)}", "") for index, option in enumerate(options, 1)))
        answer = await ask_here(f"Choose 1-{len(options)} (Esc leaves): ", context=context)
        if answer is None:
            return None
        if (index := _selection(answer, len(options))) is None:
            continue
        option = options[index]
        if option.room is not None:
            return option.room
        try:
            if option.attach is not None and (created := await _choose_attachment(
                    client, option, placement, ask_here, say, same_profile, check_connection)) is not None:
                try:
                    check_connection()
                except WireError:
                    say(f"Created {safe_text(_room_label(created))}.")
                    raise
                return created
            if option.pick and (picked := await pick_project(
                    client, ask_here, say, profile_scope=placement.profile, match_profile=match_profile)) is not None:
                return picked
        except WireError as exc:
            # A changed connection before the grant or after a confirmed creation is not a lost reply.
            if option.attach is not None or isinstance(exc, WrongProfile):
                raise
            check_connection()
            say(f"That did not work: {reason(exc)}")
        except Exception as exc:
            say(f"That did not work: {reason(exc)}")
            if option.attach is not None:
                say("Check Projects before trying to create this room again.")
                options = tuple(item for item in options if item.attach != option.attach)
            check_connection()
    return None
