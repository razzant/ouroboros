"""W2-F3 pins: ``/api/state`` serves the runtime repo identity honestly.

On a source-mode install nothing ever stamps ``current_branch``/``current_sha``
into state.json, so the endpoint answered ``sha: ""`` / ``branch: null`` while
the process demonstrably ran from a real git checkout. The fix reads the ACTUAL
checkout (read-only, stdlib file reads — worktree pointers, loose and packed
refs, symbolic refs to names Git accepts, detached HEAD): its commit outranks a
supervisor stamp, which is served whole only when the checkout names none, and
nothing is invented when both sides are silent. ``served_ui.revision``
separately names the commit of the tree ServedUI pinned for the builtin files (#3436).
"""

from __future__ import annotations

import asyncio
import json
import types

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway.state import _git_checkout_identity, _runtime_repo_identity
from ouroboros import usage_store


SHA = "1234567890abcdef1234567890abcdef12345678"
OTHER = "fedcba0987654321fedcba0987654321fedcba09"
THIRD = "a1b2c3d4" * 5
FOURTH = "0f1e2d3c" * 5
STAMP = {"current_branch": "managed-branch", "current_sha": OTHER}
SILENT = {"current_branch": None, "current_sha": None}


def _plain_checkout(root, *, branch="ouroboros", sha=SHA, packed=False):
    gitdir = root / ".git"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text(f"ref: refs/heads/{branch}\n", encoding="utf-8")
    if packed:
        (gitdir / "packed-refs").write_text(
            "# pack-refs with: peeled fully-peeled sorted \n"
            f"{OTHER} refs/heads/unrelated\n"
            f"{sha} refs/heads/{branch}\n"
            f"^{OTHER}\n",
            encoding="utf-8",
        )
    else:
        ref = gitdir / "refs" / "heads" / branch
        ref.parent.mkdir(parents=True)
        ref.write_text(sha + "\n", encoding="utf-8")
    return root


def test_reads_a_plain_checkout_with_a_loose_ref(tmp_path):
    repo = _plain_checkout(tmp_path / "repo")
    assert _git_checkout_identity(repo) == ("ouroboros", SHA)


def test_reads_a_packed_ref_and_skips_peeled_lines(tmp_path):
    repo = _plain_checkout(tmp_path / "repo", packed=True)
    assert _git_checkout_identity(repo) == ("ouroboros", SHA)


def test_reads_a_linked_worktree_through_its_pointer_and_commondir(tmp_path):
    main = _plain_checkout(tmp_path / "main", branch="feature/lane")
    worktree_gitdir = tmp_path / "main" / ".git" / "worktrees" / "wt"
    worktree_gitdir.mkdir(parents=True)
    (worktree_gitdir / "HEAD").write_text("ref: refs/heads/feature/lane\n", encoding="utf-8")
    (worktree_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {worktree_gitdir}\n", encoding="utf-8")
    # The main checkout must not shadow the branch ref lookup.
    assert main.exists()
    assert _git_checkout_identity(worktree) == ("feature/lane", SHA)


def test_a_linked_worktree_reads_per_worktree_refs_in_its_own_git_directory(tmp_path):
    """Git keeps ``refs/worktree/``, ``refs/bisect/`` and ``refs/rewritten/`` per worktree, in the worktree's own Git
    directory and never packed, every other ref in the common one: a linked worktree reads its own such ref, never the
    main worktree's of the same name, and through it a shared branch where Git keeps that."""
    main = _plain_checkout(tmp_path / "main", branch="feature/lane")
    common, own = main / ".git", main / ".git" / "worktrees" / "wt"
    own.mkdir(parents=True)
    (own / "commondir").write_text("../..\n", encoding="utf-8")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {own}\n", encoding="utf-8")
    for gitdir, value in ((common, OTHER), (own, THIRD)):  # one name in each worktree
        (gitdir / "refs" / "worktree").mkdir(parents=True, exist_ok=True)
        (gitdir / "refs" / "worktree" / "base").write_text(value + "\n", encoding="utf-8")
        (gitdir / "HEAD").write_text("ref: refs/worktree/base\n", encoding="utf-8")
    assert _git_checkout_identity(worktree) == ("refs/worktree/base", THIRD)
    assert _git_checkout_identity(main) == ("refs/worktree/base", OTHER)
    (own / "refs" / "worktree" / "base").write_text("ref: refs/heads/feature/lane\n", encoding="utf-8")
    assert _git_checkout_identity(worktree) == ("refs/worktree/base", SHA)


def test_detached_head_has_a_sha_and_honestly_no_branch(tmp_path):
    gitdir = tmp_path / "repo" / ".git"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text(SHA + "\n", encoding="utf-8")
    assert _git_checkout_identity(tmp_path / "repo") == (None, SHA)


def test_unreadable_layouts_degrade_to_unknown_not_invented(tmp_path):
    assert _git_checkout_identity(tmp_path / "nowhere") == (None, "")
    repo = tmp_path / "notgit"
    repo.mkdir()
    (repo / ".git").write_text("not a gitdir pointer\n", encoding="utf-8")
    assert _git_checkout_identity(repo) == (None, "")


def test_a_symbolic_branch_ref_names_its_target_commit_never_its_own_text(tmp_path):
    """``git symbolic-ref refs/heads/alias refs/heads/main`` stores ``ref: refs/heads/main``: the alias names main's
    commit, packed or loose, and moves with it. A chain past Git's bound or a value that is no whole object name is
    unknown, never the text a projection would cut to ``ref: ref`` for every commit."""
    repo = _plain_checkout(tmp_path / "repo", branch="main", packed=True)
    heads = repo / ".git" / "refs" / "heads"
    heads.mkdir(parents=True)
    (heads / "alias").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/alias\n", encoding="utf-8")
    assert _git_checkout_identity(repo) == ("alias", SHA)
    (heads / "main").write_text(OTHER + "\n", encoding="utf-8")  # a loose ref outranks the packed line
    assert _git_checkout_identity(repo) == ("alias", OTHER)
    (heads / "release").mkdir()
    (heads / "release" / "v1.2").write_text(SHA + "\n", encoding="utf-8")
    (heads / "alias").write_text("ref:refs/heads/release/v1.2\n", encoding="utf-8")
    assert _git_checkout_identity(repo) == ("alias", SHA)
    (heads / "alias").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (heads / "main").write_text("ref: refs/heads/alias\n", encoding="utf-8")  # a cycle
    assert _git_checkout_identity(repo) == ("alias", "")
    (heads / "main").write_text("not an object name\n", encoding="utf-8")
    assert _git_checkout_identity(repo) == ("alias", "")
    (repo / ".git" / "HEAD").write_text(SHA[:12] + "\n", encoding="utf-8")  # a detached prefix is no commit id
    assert _git_checkout_identity(repo) == (None, "")


def test_a_ref_packed_away_mid_read_is_its_packed_line_and_a_refused_read_is_unknown(tmp_path, monkeypatch):
    """``git pack-refs --prune`` writes the packed line, then removes the loose file: a loose read that finds the file
    gone reads the commit Git still names in ``packed-refs``. A loose file that exists but cannot be read is a failed
    read, unknown, never an older packed line."""
    import pathlib

    repo = _plain_checkout(tmp_path / "repo")
    gitdir, real = repo / ".git", pathlib.Path.read_text
    loose = gitdir / "refs" / "heads" / "ouroboros"

    def packed_away_first(path, *args, **kwargs):
        if path == loose and loose.exists():  # Git's order: the packed line, then the prune
            (gitdir / "packed-refs").write_text(f"{THIRD} refs/heads/ouroboros\n", encoding="utf-8")
            loose.unlink()
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", packed_away_first)
    assert _git_checkout_identity(repo) == ("ouroboros", THIRD)
    loose.write_text(FOURTH + "\n", encoding="utf-8")

    def refused(path, *args, **kwargs):
        if path == loose:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", refused)
    assert _git_checkout_identity(repo) == (None, "")


@pytest.mark.parametrize("head, stamp, served", [
    ("branch", STAMP, ("ouroboros", SHA)),  # the commit on disk outranks the recorded one
    ("detached", STAMP, (None, SHA)),  # a detached HEAD has no branch, never the stamp's
    ("branch", SILENT, ("ouroboros", SHA)),  # source mode: nothing was recorded
    ("absent", STAMP, ("managed-branch", OTHER)),  # no checkout: the recorded pair, whole
    ("unborn", {"current_branch": None, "current_sha": OTHER}, (None, OTHER)),  # whole: never HEAD's branch beside it
    ("unborn", {"current_branch": "managed-branch", "current_sha": None}, ("ouroboros", "")),  # no recorded commit
], ids=["stamped", "detached", "source-mode", "no-checkout", "recorded-sha-only", "recorded-branch-only"])
def test_the_commit_on_disk_wins_over_the_whole_recorded_pair(tmp_path, monkeypatch, head, stamp, served):
    import ouroboros.config as config

    repo = tmp_path / "repo"
    if head != "absent":
        _plain_checkout(repo)
    if head == "detached":
        (repo / ".git" / "HEAD").write_text(SHA + "\n", encoding="utf-8")
    if head == "unborn":
        (repo / ".git" / "refs" / "heads" / "ouroboros").unlink()
    monkeypatch.setattr(config, "REPO_DIR", repo)
    assert _runtime_repo_identity(stamp) == served


@pytest.mark.parametrize("stamped", [False, True])
@pytest.mark.parametrize("detached", [False, True])
def test_api_state_serves_the_honest_identity(tmp_path, monkeypatch, stamped, detached):
    from ouroboros.gateway.state import api_state
    import ouroboros.config as config
    from supervisor import queue, state, workers

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    (root / "logs").mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    usage_store.migrate_from_journal(root)
    repo = _plain_checkout(tmp_path / "repo")
    if detached:
        (repo / ".git" / "HEAD").write_text(SHA + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    monkeypatch.setattr(state, "load_state", lambda: (
        {"current_branch": "managed-branch", "current_sha": OTHER}
        if stamped else {"current_branch": None, "current_sha": None}
    ))
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(queue, "get_evolution_status_snapshot", lambda **_kwargs: {})
    request = Request({
        "type": "http", "method": "GET", "path": "/api/state", "headers": [],
        "query_string": b"", "scheme": "http", "server": ("test", 80),
        "client": ("test", 1),
        "app": types.SimpleNamespace(
            state=types.SimpleNamespace(drive_root=root, app_start=0.0),
        ),
    })

    response = asyncio.run(api_state(request))
    payload = json.loads(response.body)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"  # #1139: the page's build check reads this sha
    # Stamped or not, the commit on disk: the ``sha`` a page older than ``served_ui.revision`` compares.
    assert (payload["branch"], payload["sha"]) == (None if detached else "ouroboros", SHA[:8]), payload
    # The published schema must accept what the real state endpoint sends,
    # not invent a branch merely to satisfy a string-only consumer.
    import jsonschema
    from ouroboros.gateway.schema import contract_document

    schema = contract_document()["schemas"]["StateResponse"]["properties"]["branch"]
    jsonschema.validate(payload["branch"], schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(123, schema)


def _move(checkout, sha):
    (checkout / ".git" / "refs" / "heads" / "ouroboros").write_text(sha + "\n", encoding="utf-8")


def _served_ui(monkeypatch, repo, package=None):
    """A real ServedUI: ``repo``'s own ``web/``, or, without one, the ``web`` package installed in ``package``."""
    import importlib.util

    from ouroboros.server_web import ServedUI

    (package or repo).joinpath("web").mkdir(parents=True)
    real, origin = importlib.util.find_spec, str((package or repo) / "web" / "__init__.py")
    with monkeypatch.context() as patch:
        patch.setattr(importlib.util, "find_spec", lambda name, *rest: (
            types.SimpleNamespace(origin=origin) if name == "web" else real(name, *rest)))
        return ServedUI(repo)


@pytest.fixture
def state_http(tmp_path, monkeypatch):
    """``read()`` is one app's ``GET /api/state`` again: (branch, sha), ``served_ui`` and the publication generation."""
    from ouroboros import utils
    from ouroboros.gateway.state import api_state
    from ouroboros.gateway.state_publication import GENERATION_HEADER
    from supervisor import queue, state, workers

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    (root / "logs").mkdir(parents=True)
    usage_store.migrate_from_journal(root)
    monkeypatch.setattr(utils, "_RACY_NS", 0)  # this test's files are seconds old
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(queue, "get_evolution_status_snapshot", lambda **_kwargs: {})
    app = Starlette(routes=[Route("/api/state", api_state)])
    app.state.drive_root, app.state.app_start = root, 0.0
    with TestClient(app) as client:
        def serve(served_ui, stamp):
            app.state.served_ui = served_ui
            monkeypatch.setattr(state, "load_state", lambda: dict(stamp))

            def read():
                response = client.get("/api/state")
                assert response.status_code == 200, response.text
                assert response.headers["cache-control"] == "no-store"
                body = response.json()
                return (body["branch"], body["sha"]), body["served_ui"], int(response.headers[GENERATION_HEADER])
            return read

        yield serve


def test_one_tree_moves_sha_and_revision_together_past_a_fixed_supervisor_stamp(tmp_path, monkeypatch, state_http):
    """A commit of the served checkout moves ``sha`` (what a page older than ``served_ui.revision`` compares) and the
    revision together in a new publication while the supervisor's stamp stays at OTHER; an unchanged commit reuses the
    publication. One tree is one observation per refresh, which the key and the body share."""
    import ouroboros.config as config
    from ouroboros.gateway import state as gateway_state

    repo = _plain_checkout(tmp_path / "repo")
    monkeypatch.setattr(config, "REPO_DIR", repo)
    reads, real = [], gateway_state._git_checkout_identity
    monkeypatch.setattr(gateway_state, "_git_checkout_identity", lambda tree: reads.append(tree) or real(tree))
    read = state_http(_served_ui(monkeypatch, repo), STAMP)

    first = read()
    assert first == (("ouroboros", SHA[:8]), {"source": "builtin", "revision": SHA[:8]}, first[2])
    assert reads == [repo]
    assert read() == first and len(reads) == 2  # a reused publication still observes once
    _move(repo, THIRD)
    second = read()
    assert second[:2] == (("ouroboros", THIRD[:8]), {"source": "builtin", "revision": THIRD[:8]}) and second[2] > first[2]
    assert read() == second


def test_a_publication_carries_the_one_observation_its_key_was_made_of(tmp_path, monkeypatch, state_http):
    """A commit lands right after the refresh observed the checkout: the body names the commit the key was made of,
    never a later read under that key, and the next read observes the move as a new publication."""
    import ouroboros.config as config
    from ouroboros.gateway import state as gateway_state

    repo = _plain_checkout(tmp_path / "repo")
    monkeypatch.setattr(config, "REPO_DIR", repo)
    real = gateway_state._git_checkout_identity

    def observe_then_move(tree):
        seen = real(tree)
        _move(repo, THIRD)
        return seen

    monkeypatch.setattr(gateway_state, "_git_checkout_identity", observe_then_move)
    read = state_http(_served_ui(monkeypatch, repo), STAMP)
    first = read()
    assert first[:2] == (("ouroboros", SHA[:8]), {"source": "builtin", "revision": SHA[:8]})
    second = read()
    assert second[:2] == (("ouroboros", THIRD[:8]), {"source": "builtin", "revision": THIRD[:8]}) and second[2] > first[2]
    assert read() == second


def test_a_builtin_web_linked_from_another_checkout_names_that_checkouts_commit(tmp_path, monkeypatch, state_http):
    """``REPO_DIR/web`` an ordinary symlink to another checkout's ``web/`` serves that checkout's files: the revision
    is its commit and moves with it, while ``sha`` stays the core checkout's."""
    import ouroboros.config as config
    from ouroboros.server_web import ServedUI

    repo, other = _plain_checkout(tmp_path / "repo"), _plain_checkout(tmp_path / "other", sha=THIRD)
    (other / "web").mkdir()
    try:
        (repo / "web").symlink_to(other / "web", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no directory symlinks on this platform or account")
    monkeypatch.setattr(config, "REPO_DIR", repo)
    read = state_http(ServedUI(repo), STAMP)
    first = read()
    assert first[:2] == (("ouroboros", SHA[:8]), {"source": "builtin", "revision": THIRD[:8]})
    _move(other, FOURTH)
    second = read()
    assert second[:2] == (("ouroboros", SHA[:8]), {"source": "builtin", "revision": FOURTH[:8]})
    assert second[2] > first[2]


@pytest.mark.parametrize("own_git", ["checkout", "unborn", "pointer-to-nothing"])
def test_a_builtin_web_with_its_own_git_names_its_own_commit_never_the_enclosing_one(
        tmp_path, monkeypatch, state_http, own_git):
    """The served ``web/`` is itself a checkout (a submodule or worktree with ``index.html`` at its root): its own
    ``.git`` names the revision and moves it while the core checkout stays put; own metadata that names no commit is
    an explicit unknown, never the enclosing core checkout's commit."""
    import ouroboros.config as config
    from ouroboros.server_web import ServedUI

    repo, web = _plain_checkout(tmp_path / "repo"), tmp_path / "repo" / "web"
    if own_git == "checkout":
        _plain_checkout(web, sha=THIRD)
    elif own_git == "unborn":
        (web / ".git").mkdir(parents=True)
        (web / ".git" / "HEAD").write_text("ref: refs/heads/ouroboros\n", encoding="utf-8")
    else:
        web.mkdir()
        (web / ".git").write_text("gitdir: ../.git/modules/web\n", encoding="utf-8")  # its module directory is gone
    monkeypatch.setattr(config, "REPO_DIR", repo)
    read = state_http(ServedUI(repo), STAMP)
    first = read()
    assert first[:2] == (("ouroboros", SHA[:8]),
                         {"source": "builtin", "revision": THIRD[:8] if own_git == "checkout" else ""})
    if own_git == "checkout":
        _move(web, FOURTH)
        second = read()
        assert second[:2] == (("ouroboros", SHA[:8]), {"source": "builtin", "revision": FOURTH[:8]})
        assert second[2] > first[2]
    else:
        _move(repo, FOURTH)
        assert read()[:2] == (("ouroboros", FOURTH[:8]), {"source": "builtin", "revision": ""})


def test_a_packages_revision_and_the_checkouts_sha_move_apart(tmp_path, monkeypatch, state_http):
    """The builtin files come from an installed package in its own checkout: ``REPO_DIR`` moving is ``sha`` alone,
    past the supervisor's stamp; the package moving is the page's revision alone."""
    import ouroboros.config as config

    repo = _plain_checkout(tmp_path / "repo")
    package = _plain_checkout(tmp_path / "site", sha=THIRD)
    monkeypatch.setattr(config, "REPO_DIR", repo)
    read = state_http(_served_ui(monkeypatch, repo, package), STAMP)

    first = read()
    assert first[:2] == (("ouroboros", SHA[:8]), {"source": "builtin", "revision": THIRD[:8]})
    assert read() == first
    _move(repo, FOURTH)
    second = read()
    assert second[:2] == (("ouroboros", FOURTH[:8]), first[1]) and second[2] > first[2]
    _move(package, SHA)
    third = read()
    assert third[:2] == (second[0], {"source": "builtin", "revision": SHA[:8]}) and third[2] > second[2]
    assert read() == third


@pytest.mark.parametrize("package_git", ["absent", "unborn-ref"])
def test_an_unattributable_package_is_an_explicit_unknown_never_the_checkouts_commit(
        tmp_path, monkeypatch, state_http, package_git):
    """Neither side borrows the other's commit: a package without one stays ``revision: ""`` while the core checkout
    moves, and a core checkout that stops naming one serves the supervisor's recorded pair, whole."""
    import ouroboros.config as config

    repo, package = _plain_checkout(tmp_path / "repo"), tmp_path / "site"
    if package_git == "unborn-ref":
        (package / ".git").mkdir(parents=True)
        (package / ".git" / "HEAD").write_text("ref: refs/heads/ouroboros\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_DIR", repo)
    read = state_http(_served_ui(monkeypatch, repo, package), STAMP)
    unknown = {"source": "builtin", "revision": ""}
    assert read()[:2] == (("ouroboros", SHA[:8]), unknown)
    _move(repo, THIRD)
    assert read()[:2] == (("ouroboros", THIRD[:8]), unknown)
    (repo / ".git" / "HEAD").unlink()  # the core checkout names no commit any more
    assert read()[:2] == (("managed-branch", OTHER[:8]), unknown)


@pytest.mark.parametrize("value", ["directory", "none"])
def test_another_interface_carries_no_builtin_revision(tmp_path, monkeypatch, state_http, value):
    import ouroboros.config as config
    from ouroboros.server_web import select_ui

    repo, custom = _plain_checkout(tmp_path / "repo"), tmp_path / "ui"
    custom.mkdir()
    (custom / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_DIR", repo)
    served = _served_ui(monkeypatch, repo)
    selection = select_ui(str(custom) if value == "directory" else "none", served.builtin_dir)
    served._current = served._current._replace(selection=selection)
    read = state_http(served, SILENT)
    assert read()[:2] == (("ouroboros", SHA[:8]), {"source": value})
    _move(repo, THIRD)
    assert read()[:2] == (("ouroboros", THIRD[:8]), {"source": value})


def test_the_published_schema_accepts_the_builtin_revision_and_its_absence():
    import jsonschema

    from ouroboros.gateway.schema import contract_document

    schema = contract_document()["schemas"]["StateResponse"]["properties"]["served_ui"]
    for served in ({"source": "builtin", "revision": ""}, {"source": "builtin"}, {"source": "none"}):
        jsonschema.validate(served, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"source": "builtin", "revision": None}, schema)


def test_api_state_failure_is_not_stored_either(tmp_path, monkeypatch):
    """#1139: a cached 500 would hide the recovered state as surely as a stale sha."""
    from ouroboros.gateway import state as gateway_state

    def broken(_request, direct=None, checkout=None, authors=None):
        raise RuntimeError("state snapshot unavailable")

    monkeypatch.setattr(gateway_state, "_state_snapshot", broken)
    request = Request({"type": "http", "method": "GET", "path": "/api/state", "headers": [], "query_string": b"",
                       "app": types.SimpleNamespace(state=types.SimpleNamespace(drive_root=tmp_path))})
    response = asyncio.run(gateway_state.api_state(request))
    assert response.status_code == 500
    assert json.loads(response.body) == {"error": "state snapshot unavailable"}
    assert response.headers["cache-control"] == "no-store"
