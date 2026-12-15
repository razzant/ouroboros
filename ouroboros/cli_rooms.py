"""Terminal room choice, from the server's Project list and (only for our installation) the caller's folder.

The verified local HTTP transport already used by program notes carries both the list used to match a local folder
and any subsequent grant of that folder. The general session transport cannot carry that grant: a user-supplied
URL, proxy or redirect must not receive it. The app's inner CLI may not know the caller's actual folder at all.
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import urllib.parse
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from ouroboros.cli_interactive_wire import detachable_io, detachable_write

MAIN_CHAT_ID = 1
PICK_LIMIT = 30
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ud800-\udfff]")


def safe_text(value: Any) -> str:
    """Render one label/path/error on one terminal line, without terminal commands or direction overrides."""
    return _CONTROL.sub(lambda m: ascii(m[0])[1:-1], str(value))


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


@dataclass(frozen=True)
class Placement:
    room: Room | None = None
    note: str = ""
    options: tuple[Option, ...] = ()


def room_of(row: Any) -> Room:
    """A Project reply names a Project chat; a malformed reply must not route the next message into Main."""
    from ouroboros.project_facts import explicit_project_id_ok

    if not isinstance(row, dict):
        raise ValueError("the response did not name a Project")
    chat, pid, root = row.get("chat_id"), row.get("id"), row.get("working_dir", "")
    if (type(chat) is not int or chat in (0, MAIN_CHAT_ID) or not isinstance(pid, str)
            or not explicit_project_id_ok(pid) or not isinstance(root, str) or "\x00" in root):
        raise ValueError("the response did not identify a usable Project room")
    generation = row.get("routing_generation")
    return Room(chat, pid, str(row.get("name") or pid), root, generation if type(generation) is int else None)


def endpoint(base_url: str) -> urllib.parse.SplitResult:
    """A session addresses an HTTP(S) origin, not a path, query or URL-embedded credential."""
    if _CONTROL.search(base_url) or any(c.isspace() for c in base_url):
        raise ValueError("Give an HTTP or HTTPS server address without spaces or control characters.")
    parsed = urllib.parse.urlsplit(base_url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment or parsed.port == 0):
        raise ValueError("Give an HTTP or HTTPS server address without a path, query or credentials.")
    return parsed


def installed_owner_client() -> Any:
    """The live main binding of the configured installation, independent of any port hint."""
    from ouroboros import cli_local_http
    from ouroboros.cli import ConnectionCLIError

    binding = cli_local_http.main_binding()
    if binding.get("host") not in (cli_local_http.LOOPBACK, "0.0.0.0"):
        raise ConnectionCLIError("This installation's main server does not listen on IPv4 loopback.")
    return cli_local_http.LocalOwnerClient(binding)


def local_owner_client(base_url: str) -> Any:
    """Return the addressed installation's direct owner client, or None without evidence.

    Do not use ``serves_data_root`` here: its legacy record and inferred port are not evidence that the HTTP
    origin used this binding. The verified client uses neither redirects nor proxies, and checks the accepted
    connection's recorded process on Windows.
    """
    from ouroboros import cli_local_http
    from ouroboros.cli import ConnectionCLIError

    try:
        url = endpoint(base_url)
        if url.scheme != "http" or url.hostname != cli_local_http.LOOPBACK or url.port is None:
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


def open_projects(client: Any) -> tuple[list[dict[str, Any]], bool]:
    """Usable open Projects; any unreadable active identity leaves absence unproved."""
    answer = client.request("GET", "/api/projects?all=1")
    if not isinstance(answer, dict) or not isinstance(answer.get("projects"), list):
        raise ValueError("the server did not return its Projects list")
    rows, complete = [], answer.get("complete") is True
    for row in answer["projects"]:
        if not isinstance(row, dict):
            complete = False
        elif row.get("lifecycle", "active") == "active" and not row.get("closed"):
            try:
                room_of(row)
            except ValueError:
                complete = False
            else:
                rows.append(row)
    return rows, complete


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


def _attach_options(folder: str) -> tuple[Option, ...]:
    root = attach_folder(folder)
    # The write endpoint strips the path, and the JSON wire is UTF-8. Never offer a grant of different bytes.
    if root != root.strip() or any(0xD800 <= ord(ch) <= 0xDFFF for ch in root):
        return ()
    from ouroboros.projects_registry import PROJECT_NAME_MAX

    name = (os.path.basename(root).strip() or "Folder")[:PROJECT_NAME_MAX].rstrip()
    return (Option(f'Create Project "{name}" in {root} (allows Ouroboros to read and change files there)',
                   attach=(name, root)),)


MAIN_OPTION = Option("Talk in Main without attaching this folder", room=Room())
PICK_OPTION = Option("Open another Project", pick=True)


def _room_label(room: Room) -> str:
    return f"{room.title} [{room.project_id}] · {room.root or '(no folder)'}"


def place(client: Any, folder: str) -> Placement:
    """Resolve the caller's folder; without adequate evidence, put the choice before the first send."""
    if not folder:
        return Placement(note="Choose where to talk.", options=(Option("Main", room=Room()), PICK_OPTION))
    others = (MAIN_OPTION, PICK_OPTION)
    local = local_owner_client(client.base_url)
    if local is None:
        return Placement(note="This terminal's folder is not available to the selected installation.", options=others)
    if not os.path.isabs(folder) or not os.path.isdir(folder):
        return Placement(note="This terminal's folder could not be read.", options=others)

    from ouroboros.project_facts import folder_owner

    try:
        rows, complete = open_projects(local)
        if complete:
            found = folder_owner(rows, folder)
    except Exception as exc:
        return Placement(note=f"This folder's Project is unknown: {reason(exc)}", options=others)
    if not complete:
        return Placement(note="The Projects list is incomplete; this folder's Project is unknown.", options=others)
    if found["status"] == "ambiguous":
        candidates = [room_of({**row, "id": row["project_id"]}) for row in found["candidates"]]
        return Placement(note=f"Several Projects match {folder}.",
                         options=tuple(Option(f"Open {_room_label(room)}", room=room) for room in candidates) + others)
    if found["status"] == "no_match":
        return _offer_attach(folder, f"No open Project matches {folder}.", others)
    room = room_of(found["project"])
    if found["status"] == "ancestor" and nested_checkout(folder, room.root):
        return _offer_attach(folder, f"{folder} is a separate checkout under {room.root}.",
                             (Option(f"Open {_room_label(room)}", room=room), *others))
    return Placement(room=room)


def _offer_attach(folder: str, note: str, others: tuple[Option, ...]) -> Placement:
    attach = _attach_options(folder)
    if not attach:
        note += " Its path cannot be attached exactly."
    return Placement(note=note, options=attach + others)


def reason(exc: BaseException) -> str:
    """The server's answer to a refusal, or the error's own words, safe to show in the terminal."""
    payload = getattr(exc, "payload", None)
    detail = payload.get("error") if isinstance(payload, dict) else None
    return safe_text((detail.strip() if isinstance(detail, str) else "") or str(exc) or type(exc).__name__)


def attach(client: Any, name: str, folder: str, before_send: Callable[[], None]) -> Room:
    local = local_owner_client(client.base_url)
    if local is None:
        raise ValueError("The local installation could not be verified. No folder was sent.")
    local.before_send = before_send
    answer = local.request("POST", "/api/projects", {"name": name, "path": folder})  # no Git initialization
    room = room_of(answer.get("project") if isinstance(answer, dict) else None)
    if not room.root or not _same_folder(room.root, folder):
        raise ValueError("The response did not confirm this folder. Check the Projects list before sending.")
    return room


Ask = Callable[[str], Awaitable[str | None]]


async def _choose_attachment(client: Any, name: str, folder: str, ask: Ask, say: Callable[[str], None]) -> Room | None:
    from ouroboros.cli import CLIError
    from ouroboros.project_facts import project_id_from_display_name
    from ouroboros.projects_registry import PROJECT_NAME_MAX

    while True:
        try:
            return await detachable_write(lambda check: attach(client, name, folder, check),
                                          lambda: say("Project creation unconfirmed. Check Projects before trying again."))
        except CLIError as exc:
            payload = getattr(exc, "payload", None)
            if (getattr(exc, "status_code", None) != 409 or not isinstance(payload, dict)
                    or payload.get("error_code") != "project_exists"):
                raise
            say(reason(exc))
        while True:
            replacement = ((await ask(f"New Project name for {safe_text(folder)} (Esc goes back): ")) or "").strip()
            if not replacement:
                return None
            if len(replacement) <= PROJECT_NAME_MAX and (
                    project_id_from_display_name(replacement) != project_id_from_display_name(name)):
                name = replacement
                break
            say(f"Use a different name of at most {PROJECT_NAME_MAX} characters.")


def _selection(answer: str, count: int) -> int | None:
    digits = answer.strip()
    if digits.isascii() and digits.isdecimal() and len(digits) <= len(str(count)):
        index = int(digits)
        if 1 <= index <= count:
            return index - 1
    return None


async def pick_project(client: Any, ask: Ask, say: Callable[[str], None]) -> Room | None:
    """Choose among the server's rooms, treating paths as display strings, not local paths."""
    rows, complete = await detachable_io(open_projects, client)
    if not complete:
        say("The Projects list is incomplete; only the rooms we could read are shown.")
    if not rows:
        if complete:
            say("There are no open Projects.")
        return None
    rooms = [room_of(row) for row in rows]
    shown = rooms
    while True:
        for index, room in enumerate(shown[:PICK_LIMIT], 1):
            say(f"  {index:>2}  {safe_text(_room_label(room))}")
        if len(shown) > PICK_LIMIT:
            say(f"  … {len(shown) - PICK_LIMIT} more: type part of a name or id to narrow the list")
        answer = ((await ask("Project number, name or id (Esc goes back): ")) or "").strip()
        if not answer:
            return None
        if (index := _selection(answer, min(len(shown), PICK_LIMIT))) is not None:
            return shown[index]
        needle = answer.casefold()
        shown = [room for room in rooms if needle in room.name.casefold() or needle in room.project_id.casefold()]
        if not shown:
            say("No returned Project matches." if not complete else "No Project matches.")


async def choose(client: Any, placement: Placement, ask: Ask, say: Callable[[str], None]) -> Room | None:
    """Accept one explicit choice, or leave without sending."""
    if placement.room is not None:
        return placement.room
    if placement.note:
        say(safe_text(placement.note))
    options = placement.options
    while options:
        for index, option in enumerate(options, 1):
            say(f"  {index}  {safe_text(option.label)}")
        answer = await ask(f"Choose 1-{len(options)} (Esc leaves): ")
        if answer is None:
            return None
        if (index := _selection(answer, len(options))) is None:
            continue
        option = options[index]
        if option.room is not None:
            return option.room
        try:
            if option.attach is not None and (created := await _choose_attachment(
                    client, *option.attach, ask, say)) is not None:
                return created
            if option.pick and (picked := await pick_project(client, ask, say)) is not None:
                return picked
        except Exception as exc:
            say(f"That did not work: {reason(exc)}")
            if option.attach is not None:
                say("Check Projects before trying to create this room again.")
                options = tuple(item for item in options if item is not option)
    return None
