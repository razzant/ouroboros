from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ouroboros import cli_local_http
from ouroboros import cli_rooms as rooms
from ouroboros.cli import CLIError, ConnectionCLIError, StreamInterruptedCLIError
from ouroboros.cli_interactive_wire import WireError, WrongProfile
from ouroboros.git_selection import SELECTED_GIT_ENV
from ouroboros.project_facts import folder_owner

FOLDER, CONTRACT = ("POST", "/api/projects/resolve-folder"), ("GET", "/api/contract")
LIST, CREATE = ("GET", "/api/projects?all=1"), ("POST", "/api/projects")
PAGE = ("POST", "/api/projects/page")
CLOSED = {"at": "2026-12-14", "by": "owner", "note": "Closed by owner."}
AGES = pytest.mark.parametrize("older", [False, True], ids=["resolver", "older-gateway"])


def refusal(status, kind=CLIError):
    error = kind(f"HTTP {status}")
    error.status_code, error.payload = status, None
    return error


def published(*calls):
    return {"abi_version": "7.0", "http": [{"method": method, "path": path, "typed": True} for method, path in calls]}


def page_request(**params):
    return (*PAGE, {"mode": "cli", "limit": 30, **params})


def page(rows, **fields):
    return {"projects": rows, "basis": "message", "next_key": None, "complete": True,
            "remaining": None, "total": None, "catalog_revision": None, **fields}


class ProjectGateway:
    """Only JSON gateway shapes; no server, socket, launcher or installation data."""

    base_url = "http://127.0.0.1:8765"

    def __init__(self, rows=(), *, older=False, scope="", replies=None):
        self.rows = list(rows)
        self.binding = {"host": "127.0.0.1", "port": 8765, "pid": 23, "fingerprint": {"start_time": "first"}}
        self.older = older  # no folder lookup or pages, confirmed by the contract
        self.profile = {"profile_scope": scope} if scope else {}
        self.replies = replies or {}  # by call, instead of the answers below; an exception is raised
        self.requests = []

    def request(self, method, path, data=None):
        if (method, path) == CREATE:
            self.before_send()
        self.requests.append((method, path, data))
        call = method, path
        if call in self.replies:
            if isinstance(self.replies[call], Exception):
                raise self.replies[call]
            return self.replies[call]
        if call == FOLDER:
            if self.older:
                raise refusal(404)
            return self.whole_answer(data["path"])
        if call == CONTRACT:
            return published(("GET", "/api/projects"), CREATE, *([] if self.older else [FOLDER, PAGE]))
        if call == LIST:
            return {"projects": self.rows, "complete": True, **self.profile}
        if call == PAGE:
            if self.older:
                raise WireError("Missing route", 404)
            needle = data.get("query", "").casefold()
            matches = [r for r in self.rows if r["lifecycle"] == "active" and not r.get("closed")
                       and (needle in r["name"].casefold() or needle in r["id"].casefold())]
            start = int(data.get("after", "key/0").removeprefix("key/"))
            end = start + data["limit"]
            return page(matches[start:end], total=len(matches), remaining=max(0, len(matches) - end),
                        next_key=f"key/{end}" if end < len(matches) else None, **self.profile)
        if call == CREATE:
            return {"project": row("new-room", data["path"], data["name"], chat=108)}
        pytest.fail(f"unexpected gateway request: {method} {path}")

    def whole_answer(self, folder):
        """The registry's own rule over the same rows an older gateway lists: open Projects first, else the closed."""
        def match(rows):
            found = folder_owner(rows, folder)
            homes = [item["working_dir"] for item in found["candidates"]]
            return {"status": found["status"], "candidates": [
                {key: item[key] for key in ("id", "name", "chat_id", "working_dir", "routing_generation")}
                for item in rows if item["working_dir"] in homes]}

        active = [item for item in self.rows if item["lifecycle"] == "active"]
        found = match([item for item in active if not item.get("closed")])
        closed = match([item for item in active if item.get("closed")]) if found["status"] == "no_match" else None
        return {"found": found, "closed_match": closed, "complete": True, **self.profile}


def row(pid, root, name="Project name", *, chat=27, **extra):
    return {"id": pid, "name": name, "working_dir": str(root), "chat_id": chat, "lifecycle": "active",
            "routing_generation": 1, **extra}


def reads(folder, older=False):
    """The question about the folder, and what only a gateway without it is asked next."""
    return [(*FOLDER, {"path": str(folder)}), *([(*CONTRACT, None), (*LIST, None)] if older else [])]


def resolve(monkeypatch, gateway):
    """Separate the verified transport from the session HTTP client used for explicit remote rooms."""
    monkeypatch.setattr(rooms, "local_owner_client", lambda url: gateway if url == gateway.base_url else None)
    return SimpleNamespace(base_url=gateway.base_url, request=Mock(side_effect=AssertionError("unverified transport")))


def choose(client, placement, *answers, match=None):
    inputs = iter(answers)
    lines = []

    async def ask(_, *, context=()):
        lines.extend(text for text, _ in context)
        return next(inputs)

    result = asyncio.run(rooms.choose(client, placement, ask, lines.append, match or AsyncMock(), Mock()))
    return result, lines


def assert_unknown(placement):
    """A Project we did not hear of may hold the folder: no room opens by itself, and no new one is offered."""
    assert placement.room is None and placement.profile is None and "unknown" in placement.note
    assert placement.options == (rooms.MAIN_OPTION, rooms.PICK_OPTION)


@AGES
@pytest.mark.parametrize("subfolder", [False, True])
def test_exact_and_ordinary_descendant_open_real_project(tmp_path, monkeypatch, subfolder, older):
    root = tmp_path / "root"
    folder = root / "some" / "notes"
    folder.mkdir(parents=True)
    (root / ".git").mkdir()  # locating a room never launches git for a recognized project
    gateway = ProjectGateway([row("repo", root, routing_generation=7)], older=older)
    client = resolve(monkeypatch, gateway)
    caller = folder if subfolder else root
    assert rooms.place(client, str(caller)).room == rooms.Room(27, "repo", "Project name", str(root), 7)
    assert gateway.requests == reads(caller, older)


@AGES
@pytest.mark.parametrize("linked", [False, True])
def test_nested_checkout_requires_choice_and_attaches_its_own_root(tmp_path, monkeypatch, linked, older):
    root = tmp_path / "outer"
    nested = root / "inner"
    folder = nested / "notes"
    folder.mkdir(parents=True)
    git = nested / ".git"
    if linked:
        git.write_text("gitdir: /synthetic/parent/worktrees/inner\n", encoding="utf-8")
    else:
        git.mkdir()
    executable = str(tmp_path / "selected-git")
    monkeypatch.setenv(SELECTED_GIT_ENV, executable)
    probe = Mock(return_value=subprocess.CompletedProcess([], 128, b""))
    monkeypatch.setattr(rooms.subprocess, "run", probe)
    gateway = ProjectGateway([row("outer", root)], older=older)
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(folder))
    assert probe.call_count == 1 and probe.call_args.args[0] == [executable, "rev-parse", "--show-toplevel"]
    assert placement.room is None and "separate checkout" in placement.note
    assert [(option.attach, option.name_first) for option in placement.options if option.attach] == [
        (("inner", str(nested.resolve())), False), (("inner", str(nested.resolve())), True),
    ]
    parent, _ = choose(client, placement, "2")
    assert parent.project_id == "outer" and parent.root == str(root)
    created, lines = choose(client, placement, "1")
    assert created.chat_id == 108 and created.root == str(nested.resolve())
    assert gateway.requests[-1] == ("POST", "/api/projects", {"name": "inner", "path": str(nested.resolve())})
    assert any("read and change files" in line for line in lines)


@AGES
def test_ambiguous_names_have_distinct_exact_ids_and_no_automatic_match(tmp_path, monkeypatch, older):
    first = row("one", tmp_path, "Same", routing_generation=4)
    second = row("two", tmp_path, "Same", chat=91, routing_generation=9)
    # A legacy list is in activity order, which may be the reverse of the resolver's registry order.
    gateway = ProjectGateway([second, first] if older else [first, second], older=older)
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(tmp_path))
    assert placement.room is None
    assert [option.room.project_id for option in placement.options[:2]] == [item["id"] for item in gateway.rows]
    selected, lines = choose(client, placement, "²", "1" if older else "2")
    assert selected.chat_id == 91 and selected.routing_generation == 9  # it opens at the binding that was offered
    assert any("Same [one]" in s for s in lines) and any("Same [two]" in s for s in lines)


@pytest.mark.parametrize("answers, expected", [
    (("APP", ">", "1"), "app"),
    ((">", ">", "1"), "1"),  # ID 1 also spells the first page's quick choice
    ((">", "<", "1"), "app-00"),
    (("1",), "app-00"),
    (("99", "1"), "other-00"),
    (("２", "1"), "1"),  # Unicode digits in the name are a search, not a row number.
    (("app", ">", None), None),
])
@pytest.mark.parametrize("old_server", [None, 404, 405])
def test_project_picker_reaches_late_matches_and_numeric_ids(answers, expected, old_server):
    gateway = ProjectGateway([row(f"app-{i:02}", "", f"App {i}", chat=20 + i) for i in range(rooms.PICK_LIMIT)]
                             + [row("app", "", "App", chat=51)]
                             + [row(f"other-{i:02}", "", "99" if i == 0 else "Other", chat=52 + i)
                                for i in range(rooms.PICK_LIMIT - 1)]
                             + [row("1", "", "２", chat=92)], older=bool(old_server),
                             replies={PAGE: WireError("Missing route", old_server)} if old_server else {})
    placement = rooms.Placement(options=(rooms.PICK_OPTION,))
    result, _ = choose(gateway, placement, "1", *answers, None)
    assert (result.project_id if result else None) == expected
    if old_server:
        assert gateway.requests == [page_request(), (*CONTRACT, None), (*LIST, None)]
    else:
        assert gateway.requests[0] == page_request()
        assert all(call[:2] == PAGE for call in gateway.requests)


def pick(replies, *answers):
    client = SimpleNamespace(request=Mock(side_effect=replies), local=False)
    result, lines = choose(client, rooms.Placement(options=(rooms.PICK_OPTION,)), "1", *answers, None)
    return result, lines, [c.args for c in client.request.call_args_list]


def test_project_picker_reads_only_requested_pages_and_keeps_a_search_on_back():
    first = page([row("other", "/remote/work")], next_key="unfiltered", total=1_000_000)
    one = page([row("one", "", "Straße")], next_key="?k=α/+")
    two = page([row("two", "", "Straße plan", chat=52)], next_key="opaque #2")
    last = page([row("three", "", "Straße budget", chat=53)])
    selected, lines, calls = pick([first, one, two, last, two], "STRASSE", ">", ">", "<", "1")
    assert selected.chat_id == 52
    assert calls == [page_request(), page_request(query="STRASSE"),
                     page_request(query="STRASSE", after="?k=α/+"),
                     page_request(query="STRASSE", after="opaque #2"),
                     page_request(query="STRASSE", after="?k=α/+")]
    assert any("of 1000000 · > next" in line for line in lines)
    assert any("2–2 · < previous · > next" in line for line in lines)
    assert all("of None" not in line for line in lines)


def test_project_picker_resets_search_cursor_and_renumbers_after_catalog_change():
    old = page([row("old-99", "")], next_key="stale", catalog_revision="old")
    changed = WireError("Changed", 409, {"error_code": "project_catalog_changed"})
    new = page([row("new-99", "", chat=82)], catalog_revision="new")
    selected, lines, calls = pick([old, old, changed, new], "99", ">", "<", "1")
    assert selected.project_id == "new-99"
    assert any("Projects changed" in line for line in lines)
    assert calls == [page_request(), page_request(query="99"), page_request(query="99", after="stale"),
                     page_request(query="99")]


def test_project_picker_partial_results_do_not_prove_absence_or_hide_later_rooms():
    first = page([row("first", "")])
    missing = page([], basis="activity", complete=False)
    hidden = page([row("app-deleting", "", lifecycle="deleting"), row("app-gone", "", lifecycle="tombstoned"),
                   row("app-closed", "", closed={"by": "owner"})], complete=False, next_key="more")
    found = page([row("app-open", "", chat=52)], complete=False)
    selected, lines, calls = pick([first, missing, hidden, found], "absent", "app", ">", "1")
    assert selected.project_id == "app-open"
    assert calls == [page_request(), page_request(query="absent"), page_request(query="app"),
                     page_request(query="app", after="more")]
    assert any("incomplete" in line for line in lines)
    assert "No Project matches." not in lines and "There are no open Projects." not in lines
    assert all(all(pid not in line for pid in ("app-deleting", "app-gone", "app-closed")) for line in lines)


@pytest.mark.parametrize("complete", [True, False])
def test_empty_first_page_only_proves_absence_with_coverage(complete):
    selected, lines, calls = pick([page([], complete=complete)])
    assert selected is None and calls == [page_request()]
    assert ("There are no open Projects." in lines) is complete
    assert any("incomplete" in line for line in lines) is not complete


@pytest.mark.parametrize("coverage", [{"complete": False}, {}])
def test_older_list_with_uncertain_coverage_can_offer_only_the_rooms_it_read(coverage):
    listed = {"projects": [row("visible", "")], **coverage}
    selected, lines, calls = pick([WireError("Missing", 405), published(("GET", "/api/projects")), listed],
                                  "absent", "visible", "1")
    assert selected.project_id == "visible"
    assert "No returned Project matches." in lines and "No Project matches." not in lines
    assert any("incomplete" in line for line in lines)
    assert calls == [page_request(), CONTRACT, LIST]


def test_project_picker_discards_the_old_cursor_and_rejects_an_unfiltered_search_reply():
    first = page([row("one", "")], next_key="later")
    second = page([row("two", "", chat=82)])
    selected, lines, calls = pick([first, second, first], ">", "other")
    assert selected is None and any("outside the search" in line for line in lines)
    assert calls == [page_request(), page_request(after="later"), page_request(query="other")]


@pytest.mark.parametrize("status", [0, 400, 401, 403, 409, 503])
def test_project_picker_does_not_read_all_on_other_errors(status):
    selected, lines, calls = pick([WireError("Unavailable", status, {"error_code": "other"})])
    assert selected is None and any("Unavailable" in line for line in lines)
    assert calls == [page_request()]


@pytest.mark.parametrize("status", [404, 405])
@pytest.mark.parametrize("contract", [
    published(("GET", "/api/projects"), PAGE), published(CREATE), {"http": []}, WireError("Unavailable", 503),
])
def test_missing_page_requires_a_contract_without_that_post(status, contract):
    selected, _, calls = pick([WireError("Missing", status), contract])
    assert selected is None and calls == [page_request(), CONTRACT]


@pytest.mark.parametrize("status", [404, 405])
def test_interrupted_page_refusal_is_not_an_older_gateway(status):
    error = WireError("Lost response", status)
    error.__cause__ = refusal(status, StreamInterruptedCLIError)  # Gateway wraps the local transport failure.
    selected, lines, calls = pick([error])
    assert selected is None and any("Lost response" in line for line in lines)
    assert calls == [page_request()]


@pytest.mark.parametrize("before, after", [({}, {"profile_scope": "b"}), ({"profile_scope": "a"}, {}),
                                            ({"profile_scope": "a"}, {"profile_scope": "b"})])
@pytest.mark.parametrize("step", ["search", "next", "restart"])
def test_project_picker_keeps_the_first_profile_without_a_folder_answer(before, after, step):
    replies = [page([row("old", "")], next_key="opaque", **before)]
    if step == "restart":
        replies.append(WireError("Changed", 409, {"error_code": "project_catalog_changed"}))
    replies.append(page([row("new", "")], **after))
    with pytest.raises(WrongProfile):
        pick(replies, "new" if step == "search" else ">", "1")


@AGES
@pytest.mark.parametrize("answer", ["1", "Search"])
def test_a_socket_change_while_choosing_prevents_selection_or_another_search(older, answer):
    gateway = ProjectGateway([row("notes", "")], older=older, scope="a")
    match = AsyncMock(side_effect=[None, WrongProfile("socket changed")])
    with pytest.raises(WrongProfile, match="socket changed"):
        choose(gateway, rooms.Placement(options=rooms.ROOM_OPTIONS), "2", answer, match=match)
    assert [call.args for call in match.await_args_list] == [({"profile_scope": "a"},)] * 2
    assert gateway.requests == [page_request(), *([(*CONTRACT, None), (*LIST, None)] if older else [])]


@pytest.mark.parametrize("reply", [
    WireError("Unavailable", 503), WireError("Missing", 404), {"projects": []}, None,
    page([row("wrong", "", chat=1)]), page([row("wrong", "", chat=-1)]),
    page([row("wrong", "")], profile_scope=None), page([row("wrong", "")], next_key=123),
    page([row("wrong", "")], next_key="next"), page([row("wrong", "", routing_generation=None)]),
    page([row("wrong", "")] * 31), page([], complete=1), page([], error="Unavailable"),
])
def test_failed_page_never_uses_old_choices_or_switches_to_another_list(reply):
    selected, lines, calls = pick([page([row("old", "")], next_key="next"), reply], ">")
    assert selected is None and any("That did not work" in line for line in lines)
    assert sum("Project name [old]" in line for line in lines) == 1
    assert calls == [page_request(), page_request(after="next")]


def test_confirming_a_remote_search_still_requires_the_original_connection():
    gateway = ProjectGateway([row("first", "")])
    ask = AsyncMock(side_effect=["2", "/private/path", "yes"])

    def check_connection():
        if ask.await_count == 3:
            raise WrongProfile("connection changed during confirmation")

    with pytest.raises(WrongProfile, match="during confirmation"):
        asyncio.run(rooms.choose(gateway, rooms.Placement(options=rooms.ROOM_OPTIONS), ask, Mock(),
                                 AsyncMock(), check_connection))
    assert gateway.requests == [page_request()]


def test_project_picker_keeps_pasted_paths_local_until_explicit_remote_search():
    first = page([row("a", "/server/root")])
    found = page([row("b", "", "A/B", chat=81)])
    selected, _, calls = pick([first, found], "/local/root", None, r"C:\work\repo", "n", "A/B", "y", "1")
    assert selected.project_id == "b"
    assert calls == [page_request(), page_request(query="A/B")]


@pytest.mark.parametrize("reply", [
    {"projects": [], "complete": False}, {"projects": []},
    {"projects": [{"id": "missing-chat"}], "complete": True}, {"complete": True}, None,
    {"projects": [], "complete": True, "profile_scope": 5}, refusal(503),
])
def test_missing_or_partial_registry_cannot_offer_new_project(tmp_path, monkeypatch, reply):
    gateway = ProjectGateway(older=True, replies={LIST: reply})
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(tmp_path))
    assert_unknown(placement)
    no_answer = AsyncMock(side_effect=AssertionError("nothing answered about the folder, so there is no profile"))
    selected, _ = choose(client, placement, "1", match=no_answer)
    assert selected == rooms.Room()
    assert gateway.requests == reads(tmp_path, older=True)


HERE = os.path.dirname(os.path.realpath(__file__))  # a real folder and the one above it; they are only compared
ABOVE = os.path.dirname(HERE)
HOME = {"id": "repo", "name": "Repo", "chat_id": 27, "working_dir": HERE, "routing_generation": 7}
TWIN = {**HOME, "id": "twin", "chat_id": 28}
NOBODY = {"status": "no_match", "candidates": []}


def whole(status, *candidates, closed=None, **parts):
    """The server's complete answer about a folder; the cases below each spoil one part of it."""
    return {"found": {"status": status, "candidates": list(candidates)}, "closed_match": closed, "complete": True,
            **parts}


def without(mapping, key):
    return {name: value for name, value in mapping.items() if name != key}


SPOILED = {
    "text": "not JSON", "list": [whole("exact", HOME)], "empty": {}, "error": whole("exact", HOME, error="lost"),
    "mixed-depth": whole("ambiguous", HOME, {**TWIN, "working_dir": ABOVE}),
    "duplicate-id": whole("ambiguous", HOME, {**TWIN, "id": "repo"}),
    "duplicate-chat": whole("ambiguous", HOME, {**TWIN, "chat_id": 27}),
    "incomplete": whole("exact", HOME, complete=False), "complete-number": whole("exact", HOME, complete=1),
    "complete-unsaid": without(whole("exact", HOME), "complete"),
    "found-unsaid": without(whole("exact", HOME), "found"), "found-list": whole("exact", found=[HOME]),
    "status-new": whole("nearby", HOME), "status-list": whole(["exact"], HOME),
    "candidates-unsaid": whole("exact", found={"status": "exact"}),
    "candidates-mapping": whole("exact", found={"status": "exact", "candidates": {"repo": HOME}}),
    "exact-none": whole("exact"), "exact-two": whole("exact", HOME, TWIN), "ambiguous-one": whole("ambiguous", HOME),
    "ancestor-two": whole("ancestor", {**HOME, "working_dir": ABOVE}, {**TWIN, "working_dir": ABOVE}),
    "no-match-one": whole("no_match", HOME, closed=NOBODY),
    "exact-is-above": whole("exact", {**HOME, "working_dir": ABOVE}), "ancestor-is-here": whole("ancestor", HOME),
    "ancestor-is-beside": whole("ancestor", {**HOME, "working_dir": HERE + "-other"}),
    "tie-is-beside": whole("ambiguous", HOME, {**TWIN, "working_dir": HERE + "-other"}),
    "closed-unsaid": without(whole("no_match"), "closed_match"), "closed-null": whole("no_match"),
    "closed-none": whole("no_match", closed={"status": "exact", "candidates": []}),
    "closed-is-above": whole("no_match", closed={"status": "exact", "candidates": [{**HOME, "working_dir": ABOVE}]}),
    "open-closed-unsaid": without(whole("exact", HOME), "closed_match"),
    "open-and-closed": whole("exact", HOME, closed=NOBODY),
    "profile-number": whole("exact", HOME, profile_scope=5), "profile-null": whole("exact", HOME, profile_scope=None),
    "candidate-text": whole("exact", "repo"), "folder-nul": whole("exact", {**HOME, "working_dir": HERE + "\x00"}),
    **{f"{key}-unsaid": whole("exact", without(HOME, key)) for key in HOME},
    **{f"{key}={value!r}": whole("exact", {**HOME, key: value}) for key, value in (
        ("id", ""), ("id", "../repo"), ("id", 5), ("name", None), ("name", 5),
        ("chat_id", 0), ("chat_id", rooms.MAIN_CHAT_ID), ("chat_id", True), ("chat_id", "27"),
        ("working_dir", None), ("working_dir", ""), ("working_dir", "."),
        ("routing_generation", None), ("routing_generation", True), ("routing_generation", "7"),
        ("chat_id", -1), ("routing_generation", -1))},
}


@pytest.mark.parametrize("answer", SPOILED.values(), ids=SPOILED)
def test_a_spoiled_answer_about_the_folder_is_unknown_not_partly_used(monkeypatch, answer):
    monkeypatch.chdir(HERE)  # so "" and "." would name this very folder
    gateway = ProjectGateway([row("repo", HERE)], replies={FOLDER: answer})
    assert_unknown(rooms.place(resolve(monkeypatch, gateway), HERE))
    assert gateway.requests == reads(HERE)  # neither the contract nor the whole list repairs it


@pytest.mark.parametrize("status, root", [("exact", HERE), ("ancestor", ABOVE)], ids=["exact", "ancestor"])
def test_a_whole_answer_opens_its_room_and_may_say_more(monkeypatch, status, root):
    answer = whole(status, {**HOME, "working_dir": root, "later": 1}, profile_scope="profile-a", later=1)
    placement = rooms.place(resolve(monkeypatch, ProjectGateway(replies={FOLDER: answer})), HERE)
    assert placement == rooms.Placement(room=rooms.Room(27, "repo", "Repo", root, 7), profile="profile-a")


def test_an_answered_folder_is_compared_by_what_it_is_not_by_its_spelling(tmp_path, monkeypatch):
    folder, link = tmp_path / "repo", tmp_path / "link"
    folder.mkdir()
    try:
        link.symlink_to(folder, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not create symbolic links")
    answer = whole("exact", {**HOME, "working_dir": str(link)})
    placement = rooms.place(resolve(monkeypatch, ProjectGateway(replies={FOLDER: answer})), str(folder))
    assert placement.room == rooms.Room(27, "repo", "Repo", str(link), 7)


@pytest.mark.parametrize("status", [404, 405])
def test_an_older_gateway_is_known_by_its_own_contract(tmp_path, monkeypatch, status):
    gateway = ProjectGateway([row("repo", tmp_path)], older=True, replies={FOLDER: refusal(status)})
    assert rooms.place(resolve(monkeypatch, gateway), str(tmp_path)).room.project_id == "repo"
    assert gateway.requests == reads(tmp_path, older=True)


PROJECTS = published(("GET", "/api/projects"))["http"]


@pytest.mark.parametrize("status, contract", [
    *[pytest.param(status, published(("GET", "/api/projects"), FOLDER), id=f"publishes-it-{status}")
      for status in (404, 405)],
    pytest.param(404, published(CREATE), id="not-this-api"), pytest.param(404, {}, id="empty"),
    pytest.param(404, {"http": None}, id="null"), pytest.param(404, {"http": {"GET /api/projects": {}}}, id="mapping"),
    pytest.param(404, {"http": ["GET /api/projects"]}, id="text-rows"), pytest.param(404, "not JSON", id="text"),
    pytest.param(404, {"http": PROJECTS}, id="unknown-abi"),
    pytest.param(404, {"abi_version": "7.0", "http": [*PROJECTS, {"method": "POST"}]}, id="row-without-path"),
    pytest.param(404, {"abi_version": "7.0", "http": [*PROJECTS, {"method": "POST", "path": None}]}, id="row-null-path"),
    pytest.param(404, refusal(404), id="refused"), pytest.param(404, ConnectionCLIError("no server"), id="unreachable"),
    pytest.param(404, StreamInterruptedCLIError("cut off"), id="cut-off"),
])
def test_a_refused_question_alone_does_not_prove_an_older_gateway(tmp_path, monkeypatch, status, contract):
    gateway = ProjectGateway([row("repo", tmp_path)], older=True,
                             replies={FOLDER: refusal(status), CONTRACT: contract})
    assert_unknown(rooms.place(resolve(monkeypatch, gateway), str(tmp_path)))
    assert gateway.requests == reads(tmp_path, older=True)[:2]  # the whole list is not read


@pytest.mark.parametrize("failure", [
    *(refusal(status) for status in (307, 400, 403, 409, 500, 503)), ConnectionCLIError("nothing was sent"),
    *(refusal(status, StreamInterruptedCLIError) for status in (404, 405)), StreamInterruptedCLIError("cut off"),
], ids=lambda failure: f"{type(failure).__name__}-{getattr(failure, 'status_code', 'none')}")
def test_any_other_failure_leaves_the_folder_unknown(tmp_path, monkeypatch, failure):
    gateway = ProjectGateway([row("repo", tmp_path)], older=True, replies={FOLDER: failure})
    assert_unknown(rooms.place(resolve(monkeypatch, gateway), str(tmp_path)))
    assert gateway.requests == reads(tmp_path)  # an exchange that broke off proves nothing, whatever status it carries


@AGES
@pytest.mark.parametrize("scope", ["", "profile-a"], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("known", [True, False], ids=["its-room", "an-offer"])
def test_another_data_profile_neither_opens_nor_offers_what_it_answered(tmp_path, monkeypatch, known, scope, older):
    gateway = ProjectGateway([row("repo", tmp_path)] if known else [], older=older, scope=scope)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(tmp_path))
    assert placement.profile == scope and (placement.room is not None) == known

    session = AsyncMock(side_effect=WrongProfile("another profile"))
    with pytest.raises(WrongProfile):
        choose(client, placement, match=session)  # no answer is prepared: a question here would fail differently
    session.assert_awaited_once_with({"profile_scope": scope})
    assert gateway.requests == reads(tmp_path, older)

    same = AsyncMock()
    assert choose(client, placement, "2", match=same)[0] == (placement.room or rooms.Room())
    same.assert_awaited_once_with({"profile_scope": scope})  # Main and a listed room are checked as they open


@AGES
def test_picker_must_still_serve_the_profile_which_offered_it(tmp_path, monkeypatch, older):
    gateway = ProjectGateway(scope="profile-a", older=older)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(tmp_path))
    gateway.profile = {"profile_scope": "profile-b"}
    with pytest.raises(WrongProfile):
        choose(gateway, placement, "3")


@pytest.mark.parametrize("answers", [("1",), ("4", "Other name")], ids=["offered-name", "own-name"])
def test_a_folder_is_not_granted_when_the_profile_changes_under_the_offer(tmp_path, monkeypatch, answers):
    gateway = ProjectGateway(scope="profile-a")
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(tmp_path))
    session = AsyncMock(side_effect=[None, WrongProfile("another profile")])
    with pytest.raises(WrongProfile):
        choose(client, placement, *answers, match=session)
    assert session.await_count == 2 and gateway.requests == reads(tmp_path)  # nothing was created


@AGES
def test_no_match_can_choose_main_another_room_or_create_once(tmp_path, monkeypatch, older):
    folder = tmp_path / "caller"
    folder.mkdir()
    gateway = ProjectGateway([row("closed", folder, "Previous work", closed=CLOSED),
                              dict(row("deleting", folder), lifecycle="deleting"), row("elsewhere", tmp_path / "else")],
                             older=older)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    monkeypatch.setattr(rooms, "local_owner_client", lambda _: gateway)
    placement = rooms.place(gateway, str(folder))
    selected, lines = choose(gateway, placement, "1")
    assert selected == rooms.Room()
    assert '"Previous work" is closed' in lines[0] and "reopen" in lines[0] and "/room" in lines[0]
    other, _ = choose(gateway, placement, "2", "elsewhere", "1")
    assert other.project_id == "elsewhere"
    following = [(*CONTRACT, None), (*LIST, None)] if older else [page_request(query="elsewhere")]
    assert gateway.requests == [*reads(folder, older), page_request(), *following]
    created, _ = choose(gateway, placement, "3")
    assert created.chat_id == 108 and created.root == str(folder)
    assert [call for call in gateway.requests if call[:2] == CREATE] == [
        (*CREATE, {"name": "caller", "path": str(folder)})]


@AGES
@pytest.mark.parametrize("above, twins", [(True, 1), (False, 2)], ids=["above-the-folder", "several-here"])
def test_closed_projects_are_named_but_never_offered_as_rooms(tmp_path, monkeypatch, above, twins, older):
    folder = tmp_path / "caller"
    folder.mkdir()
    gateway = ProjectGateway([row(f"old-{i}", tmp_path if above else folder, f"Previous work {i}", chat=40 + i,
                                  closed=CLOSED) for i in range(twins)], older=older)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    placement = rooms.place(resolve(monkeypatch, gateway), str(folder))
    assert ("Several closed Projects match" if twins > 1 else '"Previous work 0" is closed') in placement.note
    assert placement.room is None and placement.options[:2] == (rooms.MAIN_OPTION, rooms.PICK_OPTION)
    assert [option.attach for option in placement.options[2:]] == [("caller", str(folder))] * 2


@pytest.mark.parametrize("status, code, initial", [
    (0, "", ("1",)), (409, "different_conflict", ("1",)), (503, "project_exists", ("4", "Custom name")),
])
def test_other_attach_outcomes_are_not_main_or_replayed(tmp_path, monkeypatch, status, code, initial):
    gateway = ProjectGateway()
    client = resolve(monkeypatch, gateway)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    placement = rooms.place(client, str(tmp_path))
    if status:
        error = CLIError("Project outcome is not a definite name conflict")
        error.status_code, error.payload = status, {"error_code": code}
        gateway.request = Mock(side_effect=error)
    else:
        gateway.request = Mock(return_value={})
    picked, lines = choose(client, placement, *initial, "4", None)
    assert picked is None and any("Check Projects" in line for line in lines)
    assert sum("with a different name" in line for line in lines) == 1
    gateway.request.assert_called_once()


def test_can_name_project_before_first_create_even_when_default_id_is_retired(tmp_path, monkeypatch):
    folder = tmp_path / "old"
    folder.mkdir()
    gateway = ProjectGateway([dict(row("old", folder), lifecycle="tombstoned")])
    client = resolve(monkeypatch, gateway)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    placement = rooms.place(client, str(folder))
    assert choose(client, placement, "4", None, "2")[0] == rooms.Room()
    assert gateway.requests == reads(folder)
    created, _ = choose(client, placement, "4", "New home")
    assert created.chat_id == 108 and created.name == "New home"
    assert gateway.requests[1:] == [("POST", "/api/projects", {"name": "New home", "path": str(folder)})]


@pytest.mark.parametrize("conflicts", [0, 1, 2], ids=["free", "name-freed", "still-taken"])
def test_server_resolves_each_entered_name_after_conflict(tmp_path, monkeypatch, conflicts):
    folder = tmp_path / "b" / "my-app"
    folder.mkdir(parents=True)
    gateway = ProjectGateway([row("my-app", tmp_path / "a" / "my-app", "Old app")] if conflicts else [])
    client = resolve(monkeypatch, gateway)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    place = rooms.place(client, str(folder))
    existing = gateway.request
    conflict = CLIError("project 'my-app' already exists")
    conflict.status_code, conflict.payload = 409, {"error_code": "project_exists"}

    def request(method, path, body):
        if gateway.request.call_count <= conflicts:
            raise conflict
        return existing(method, path, body)

    gateway.request = Mock(side_effect=request)
    names = ["My App", "My App", "Other app"]
    room, _ = choose(client, place, "4", *names)
    assert room == rooms.Room(108, "new-room", names[conflicts], str(folder), 1)
    assert [c.args[2] for c in gateway.request.call_args_list] == [
        {"name": name, "path": str(folder)} for name in names[:conflicts + 1]]


@pytest.mark.parametrize("url", [
    "http://127.0.0.1", "http://127.0.0.1:9000", "http://localhost:8765", "https://127.0.0.1:8765",
    "http://127.0.0.1:8765/path", "http://remote.invalid:8765", "http://user@127.0.0.1:8765",
])
def test_unverified_origin_never_receives_caller_path(tmp_path, monkeypatch, url):
    monkeypatch.setattr(cli_local_http, "main_binding", lambda: {"port": 8765, "host": "127.0.0.1"})
    remote = ProjectGateway([row("remote", "/remote/repo", "A\x1b[2J\nB")])
    remote.base_url = url
    placement = rooms.place(remote, str(tmp_path))
    assert placement.room is None and all(option.attach is None for option in placement.options)
    assert remote.requests == []
    room, lines = choose(remote, placement, "2", "RemoTE", "1")
    assert room.project_id == "remote" and room.root == "/remote/repo"
    assert all("\x1b" not in line and "\n" not in line and str(tmp_path) not in line for line in lines)
    assert remote.requests == [page_request(), page_request(query="RemoTE")]


def test_verified_binding_owner_is_rechecked_before_create(tmp_path, monkeypatch):
    gateway = ProjectGateway()
    monkeypatch.setattr(cli_local_http, "main_binding", Mock(side_effect=[
        {"port": 8765, "host": "0.0.0.0"}, {"port": 9901, "host": "127.0.0.1"}]))
    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request",
                        lambda _owner, method, path, body=None: gateway.request(method, path, body))
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    client = SimpleNamespace(base_url=gateway.base_url)
    placement = rooms.place(client, str(tmp_path))
    assert placement.options[0].attach == (tmp_path.name, str(tmp_path))
    with pytest.raises(WrongProfile, match="No folder was sent"):
        choose(client, placement, "1", None)
    assert gateway.requests == reads(tmp_path)


@pytest.mark.parametrize("current", [
    "same",
    {"port": 8765, "host": "127.0.0.1", "pid": 99, "fingerprint": {"start_time": "second"}},
    {"port": 9901, "host": "127.0.0.1", "pid": 23, "fingerprint": {"start_time": "first"}},
    ConnectionCLIError("main server stopped"),
], ids=["same-owner", "same-port-new-pid", "moved-port", "unbound"])
def test_lookup_post_rechecks_initial_binding_in_real_before_send(tmp_path, monkeypatch, current):
    initial = {"port": 8765, "host": "127.0.0.1", "pid": 23, "fingerprint": {"start_time": "first"}}
    second = initial if current == "same" else current
    live_binding = Mock(side_effect=[dict(initial), second])
    monkeypatch.setattr(cli_local_http, "main_binding", live_binding)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    events, sent = [], []

    class Connection:
        def __init__(self, binding, _timeout):
            assert binding == initial

        def connect(self):
            assert live_binding.call_count == 1 and not sent
            events.append("connect")

        def request(self, method, path, *, body, headers):
            assert live_binding.call_count == 2  # LocalOwnerClient.before_send ran before any wire write
            events.append("request")
            sent.append((method, path, json.loads(body.decode("utf-8"))))

        def getresponse(self):
            reply = whole("no_match", closed=NOBODY, profile_scope="profile-a")
            return SimpleNamespace(status=200, read=lambda: json.dumps(reply).encode("utf-8"))

        def close(self):
            events.append("close")

    monkeypatch.setattr(cli_local_http, "_VerifiedLocalHTTPConnection", Connection)
    placement = rooms.place(SimpleNamespace(base_url="http://127.0.0.1:8765"), str(tmp_path))
    assert live_binding.call_count == 2
    if current == "same":
        assert events == ["connect", "request", "close"]
        assert sent == [(*FOLDER, {"path": str(tmp_path)})]
        assert placement.binding == initial and placement.profile == "profile-a"
        assert placement.options[0].attach == (tmp_path.name, str(tmp_path))
    else:
        assert events == ["connect", "close"] and sent == []
        assert_unknown(placement)
        assert "No folder was sent" in placement.note and placement.binding is None


@pytest.mark.parametrize("outcome", ["created", "interrupted", "before-send"])
def test_create_reports_outcome_before_lost_socket_refusal(tmp_path, monkeypatch, outcome):
    gateway = ProjectGateway()
    client = resolve(monkeypatch, gateway)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    placement = rooms.place(client, str(tmp_path))
    socket_live = True

    def check_connection():
        if not socket_live:
            raise WireError("The connection changed. Use /room to choose again.")

    original = gateway.request

    def request(method, path, body=None):
        nonlocal socket_live
        assert (method, path) == CREATE
        if outcome == "before-send":
            socket_live = False
        result = original(method, path, body)
        socket_live = False
        if outcome == "interrupted":
            raise StreamInterruptedCLIError("cut off after request")
        return result

    gateway.request = request
    lines = []

    async def ask(_, *, context=()):
        lines.extend(text for text, _ in context)
        return "1"

    with pytest.raises(WireError, match="The connection changed"):
        asyncio.run(rooms.choose(client, placement, ask, lines.append, AsyncMock(), check_connection))
    creates = [call for call in gateway.requests if call[:2] == CREATE]
    if outcome == "created":
        assert len(creates) == 1
        assert any(line.startswith(f"Created Project {tmp_path.name} [new-room] · {tmp_path}") for line in lines)
    elif outcome == "interrupted":
        assert len(creates) == 1
        assert any("That did not work: cut off after request" in line for line in lines)
        assert any("Check Projects before trying to create this room again." in line for line in lines)
    else:
        assert creates == []
        assert not any("Check Projects" in line or line.startswith("Created ") for line in lines)


@pytest.mark.skipif(os.name != "posix", reason="POSIX undecodable path component")
@AGES
def test_only_the_readable_parent_is_offered_for_a_non_utf8_folder(tmp_path, monkeypatch, older):
    parent = tmp_path.resolve()
    folder = parent / os.fsdecode(b"unreadable-\xff") / "notes"
    # Some filesystems refuse these bytes altogether. Only the parent needs a real identity.
    isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda path: path == str(folder) or isdir(path))
    gateway = ProjectGateway([row("parent", parent)], older=older, scope="profile-a")
    placement = rooms.place(resolve(monkeypatch, gateway), str(folder))
    assert gateway.requests == reads(parent, older)
    assert placement.profile == "profile-a" and placement.room is None
    assert placement.options[0].room.project_id == "parent" and not any(opt.attach for opt in placement.options)


def test_git_root_from_probe_preserves_path_bytes(tmp_path, monkeypatch):
    root = tmp_path / "check out"
    folder = root / "notes"
    folder.mkdir(parents=True)
    executable = str(tmp_path / "selected-git")
    monkeypatch.setenv(SELECTED_GIT_ENV, executable)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "wrong"))

    def git(cmd, **kw):
        assert cmd == [executable, "rev-parse", "--show-toplevel"] and kw["cwd"] == str(folder)
        assert "GIT_DIR" not in kw["env"]
        return subprocess.CompletedProcess(cmd, 0, (str(root) + "\n").encode())

    monkeypatch.setattr(rooms.subprocess, "run", git)
    assert rooms.attach_folder(str(folder)) == str(pathlib.Path(root).resolve())
