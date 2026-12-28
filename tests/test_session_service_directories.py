"""What a writable session's engine grants it besides its copy (#1775, #2070).

The host makes short physical scratch (owned by the starting task's drive) and the shared download
cache's folders, and sends them as ``execution.auxiliaryWritableRoots`` only where the route's
catalog row negotiates ``accessControl.auxiliaryWritableRoots`` and the start is an Agent
``workspace_write`` one; its instructions name exactly those places. A full-access start, which needs no
grant, gets the same owned scratch named and declared disposable, with nothing sent. Elsewhere the rights
and the request stay as they were, an unsupported ``workspace_write`` route hearing a typed limitation.
An exact retry replays the recorded request; a continuation binds the rights of its own start.
Synthetic engines and isolated roots only: no live engine, provider, Settings or database.
"""
from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import session_scratch, session_scratch_allocation, test_environment, workspace_preflight
from ouroboros.delegate_start_instructions import UNOWNED_SCRATCH, scratch_fact, scratch_place
from ouroboros.deployment_policy import DeploymentPolicyError
from ouroboros.helper_receipt import recorded_beside, service_gaps
from ouroboros.workspace_preflight import (
    PACKAGE_DOWNLOADS_DIRNAME,
    SCRATCH_UNAVAILABLE,
    SERVICE_DIRECTORIES_UNAVAILABLE,
    SESSION_SCRATCH_DIRNAME,
    ServiceDirectories,
    preparation_failure,
    session_environment_facts,
    session_service_directories,
)
from tests._private_scratch import (  # noqa: F401 -- autouse fixture, also imported from here by older suites
    _synthetic_temp_parent,
    private_children,
    qualifying_home,
    scratch_allocations,
)
from tests._delegated_transport_shared import (  # noqa: F401 -- autouse transport fixture
    _owned_gateway_uses_each_test_transport,
    _select_transport_access,
)
from tests._shared import suite_python
from tests._writable_review_shared import released_files_go

GRANTED = {"accessControl": {"auxiliaryWritableRoots": True}}
CACHES = (("uv", "UV_CACHE_DIR"), ("pip", "PIP_CACHE_DIR"), ("npm", "npm_config_cache"))
_PLATFORM_TEMP_PARENT = test_environment.session_scratch_parent


def _scratch_for(data, task, key):
    record = data / "task_drives" / task / SESSION_SCRATCH_DIRNAME / key / "scratch.json"
    row = json.loads(record.read_text(encoding="utf-8"))
    path = pathlib.Path(row["path"])
    return path / "w" if row["schema_version"] == 2 else path


def _legacy_scratch(record):
    """An explicit legacy fixture, with its payload preserved: no production migration is requested or used."""
    row = json.loads(record.read_text(encoding="utf-8"))
    container = pathlib.Path(row["path"])
    if row["schema_version"] == 1:
        return container
    legacy = container.with_name(container.name + "-legacy")
    (container / "w").rename(legacy)
    (container / session_scratch.SCRATCH_MARKER).unlink()
    container.rmdir()
    seen = legacy.lstat()
    record.write_text(json.dumps({"schema_version": 1, "path": str(legacy),
                                  "identity": [seen.st_dev, seen.st_ino]}), encoding="utf-8")
    return legacy


def _seat_scratch_for(data, task, operation):
    """A seat's scratch record lives in the seat's own home, keyed by that home's name (#2706, #2707)."""
    from ouroboros.review_checking import seat_dir

    home = seat_dir(data, task, operation)
    record = home / SESSION_SCRATCH_DIRNAME / f"seat-{home.name}" / "scratch.json"
    row = json.loads(record.read_text(encoding="utf-8"))
    container = pathlib.Path(row["path"])
    return container / "w" if row["schema_version"] == 2 else container, record


class _Catalog:
    """A catalog reader with one route row; counts reads so 'never asked' is observable."""

    engine_version = "3.22.0"

    def __init__(self, row=None, *, error=None):
        self.row, self.error, self.reads = row, error, 0

    def agent_capabilities(self, **_kw):
        self.reads += 1
        if self.error is not None:
            raise self.error
        return {"harnesses": [] if self.row is None else [{"id": "route", **self.row}]}


def _prepare(tmp_path, gateway, *, access="workspace_write", mode="agent", task_id="task-1", key="snap-1",
             execution=None, private=False):
    execution = execution or tmp_path / "copy"
    execution.mkdir(parents=True, exist_ok=True)
    return session_service_directories(gateway, "route", access=access, mode=mode, data_root=tmp_path / "data",
                                       drive_root=tmp_path / "data", task_id=task_id, key=key,
                                       execution_root=execution, private=private)


def _symlink_or_skip(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:  # e.g. Windows without the symlink privilege
        pytest.skip(f"symlinks unavailable here: {exc}")


def _negotiate(monkeypatch, engine_class, supported=True):
    """Give a suite's engine class the negotiated catalog bit on every route row."""
    original = engine_class.agent_capabilities

    def catalog(self, **_kw):
        body = original(self)
        for row in body["harnesses"]:
            row["accessControl"] = {"auxiliaryWritableRoots": supported}
        return body

    monkeypatch.setattr(engine_class, "agent_capabilities", catalog)


# --------------------------------------------------------------------------- the preparation seam

def test_a_negotiated_workspace_write_start_gets_only_its_exact_owned_directories(tmp_path):
    grant = _prepare(tmp_path, _Catalog(GRANTED))
    data = (tmp_path / "data").resolve()
    scratch = _scratch_for(data, "task-1", "snap-1")
    caches = [data / PACKAGE_DOWNLOADS_DIRNAME / name for name, _variable in CACHES]
    assert grant == ServiceDirectories(roots=tuple(map(str, (scratch, *caches))), scratch=str(scratch))
    for root in map(pathlib.Path, grant.roots):  # real, empty folders: a shallow mkdir, never an install
        assert root.is_dir() and not root.is_symlink() and not any(root.iterdir())
    made = sorted(path.relative_to(data).as_posix() for path in data.rglob("*"))
    assert made == sorted(["package-downloads", "package-downloads/npm", "package-downloads/pip",
                           "package-downloads/uv", "task_drives", "task_drives/task-1",
                           "task_drives/task-1/session_scratch_owners", "task_drives/task-1/session_scratch_owners/snap-1",
                           "task_drives/task-1/session_scratch_owners/snap-1/scratch.json",
                           "state", "state/session_scratch", "state/session_scratch/task-1",
                           "state/session_scratch/task-1/snap-1.json"])
    note = json.loads((data / "state/session_scratch/task-1/snap-1.json").read_text(encoding="utf-8"))
    assert note == {"schema_version": 1, "owner": str(data / "task_drives/task-1/session_scratch_owners/snap-1")}
    (scratch / "env-marker").write_text("kept\n", encoding="utf-8")  # the same key names the same folder again
    assert _prepare(tmp_path, _Catalog(GRANTED)) == grant
    assert (scratch / "env-marker").read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize("row", [
    None, {}, {"accessControl": True},
], ids=["route-missing", "engine-predates-row", "not-an-object"])
def test_without_the_negotiated_bit_nothing_is_prepared_or_claimed(tmp_path, row):
    grant = _prepare(tmp_path, _Catalog(row))
    assert grant.roots == () and grant.scratch == ""
    assert grant.limitation.startswith("auxiliary_roots_unsupported:")
    assert not (tmp_path / "data").exists()  # no host write for a route that grants nothing


def test_an_unreadable_catalog_is_no_support(tmp_path):
    grant = _prepare(tmp_path, _Catalog(GRANTED, error=OSError("catalog read failed")))
    assert grant.roots == () and grant.limitation.startswith("auxiliary_roots_unsupported:")
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("access, mode", [("readonly", "ask"), ("workspace_write", "ask"),
                                          ("readonly", "agent")])
def test_readonly_and_non_agent_starts_negotiate_nothing(tmp_path, access, mode):
    catalog = _Catalog(GRANTED)
    assert _prepare(tmp_path, catalog, access=access, mode=mode) == ServiceDirectories()
    assert catalog.reads == 0 and not (tmp_path / "data").exists()


@pytest.mark.parametrize("row", [GRANTED, None, {**GRANTED, "writeMechanism": "tool_policy"}],
                         ids=["negotiating", "engine-predates-row", "tool-policy"])
def test_full_access_owns_its_scratch_and_negotiates_nothing(tmp_path, row):
    """Ownership is separate from the grant: full access reaches the scratch already, so the host makes
    and records it, whatever the route row says, and sends no root and makes no cache folder."""
    catalog = _Catalog(row)
    owned = _prepare(tmp_path, catalog, access="full")
    data = (tmp_path / "data").resolve()
    scratch = _scratch_for(data, "task-1", "snap-1")
    assert owned == ServiceDirectories(roots=(), scratch=str(scratch)) and catalog.reads == 0
    assert scratch.is_dir() and not any(scratch.iterdir()) and not (data / PACKAGE_DOWNLOADS_DIRNAME).exists()
    assert _prepare(tmp_path, catalog, access="full") == owned  # the same key names the same folder again


@pytest.mark.parametrize("access, unusable, code", [
    ("full", "task_drives", SCRATCH_UNAVAILABLE),
    ("workspace_write", PACKAGE_DOWNLOADS_DIRNAME, SERVICE_DIRECTORIES_UNAVAILABLE),  # the download cache alone
])
def test_a_preparation_that_cannot_be_made_is_a_typed_gap_of_the_host(tmp_path, monkeypatch, access, unusable, code):
    """What was due is what is called missing: a grant fails whole, so a lost cache folder is never called a scratch.
    The facts say it of the host, not the engine, and leave the one rule for another place to the run's instructions;
    a failed environment read loses none of it."""
    data = tmp_path / "data"
    data.mkdir()
    (data / unusable).write_text("not a folder\n", encoding="utf-8")
    gap = _prepare(tmp_path, _Catalog(GRANTED), access=access)
    assert gap.roots == () and gap.scratch == "" and preparation_failure(gap.limitation) == code
    text = workspace_preflight.session_service_facts(gap, data)
    assert text.count(gap.limitation) == 1 and "your engine grants this run none" not in text
    assert scratch_fact() not in text and UNOWNED_SCRATCH not in text
    place = scratch_place(gap)
    assert place.startswith(scratch_fact()) and place.count(gap.limitation) == 1

    def unreadable(*_args, **_kwargs):
        raise OSError("the copy cannot be listed")

    monkeypatch.setattr(workspace_preflight, "_environment_facts", unreadable)
    assert text.rstrip("\n") in session_environment_facts(tmp_path / "copy", data_root=data, service=gap)


@pytest.mark.parametrize("limitation", [
    "", "auxiliary_roots_unsupported: fixture", "thread_turns_carry_no_grant: fixture",  # nothing was due
    None, "another_code", {"code": SCRATCH_UNAVAILABLE},  # a row this host never wrote
])
def test_only_a_failed_preparation_is_a_gap_of_its_run(limitation):
    assert preparation_failure(limitation) == "" and recorded_beside({"service_gap": limitation}) == {}
    assert scratch_place(ServiceDirectories(limitation=limitation)) == scratch_place() == scratch_fact()


def test_a_remote_engines_facts_name_its_own_host_folders_and_never_a_shared_cache(tmp_path):
    """On a remote engine every folder the facts name is this run's own on that host, made empty and removed with
    it: a granted scratch and download caches, or the full-access scratch beside a cache this computer keeps to
    itself. Nothing there is called shared or durable, as this computer's own cache is."""
    data = tmp_path / "data"
    grant = _prepare(tmp_path, _Catalog(GRANTED))
    owned = _prepare(tmp_path, _Catalog(GRANTED), access="full")
    assert grant.roots and owned.scratch and not owned.roots
    own = "this run's own folder on the engine's host, removed with its host folder and never captured."
    for service in (grant, owned):
        here, there = (workspace_preflight.session_service_facts(service, data, remote=remote) for remote in (0, 1))
        assert "Shared download cache" in here and "Shared download cache" not in there
        assert own in there and own not in here and f"the scratch {service.scratch} for disposable" in there
    there = workspace_preflight.session_service_facts(grant, data, remote=True)
    assert ("- Download caches on the engine's host: this run's own folders, empty at start, removed with its host "
            "folder and never shared across sessions: " + ", ".join(
                f"{variable}={root}" for (_name, variable), root in zip(CACHES, grant.roots[1:]))) in there
    assert ("- Download cache: the Ouroboros host's package-download cache is local to that computer and is not "
            "mounted on this remote engine") in workspace_preflight.session_service_facts(owned, data, remote=True)


POSIX = pytest.mark.skipif(os.name != "posix", reason="the private scratch home is a macOS and Linux path")


@POSIX
@pytest.mark.parametrize("mask", [0o002, 0o077], ids=["group-writable-default", "private"])
def test_a_full_in_place_start_takes_one_new_home_child_and_every_other_start_keeps_the_shared_parent(tmp_path, monkeypatch, mask):
    home = qualifying_home(tmp_path, monkeypatch)
    old = os.umask(mask)  # a plain mkdir of ``w`` would be 0775 under the first mask
    try:
        owned = _prepare(tmp_path, _Catalog(GRANTED), access="full", key="in-place-1", private=True)
    finally:
        os.umask(old)
    scratch = _scratch_for(tmp_path / "data", "task-1", "in-place-1")
    assert owned == ServiceDirectories(roots=(), scratch=str(scratch))  # owned and named: no grant, no gap
    assert scratch.parent.parent == home and private_children(home) == [scratch.parent.name]  # no shared parent anywhere
    assert [stat.S_IMODE(folder.lstat().st_mode) for folder in (scratch.parent, scratch)] == [0o700, 0o700]
    record = tmp_path / "data/task_drives/task-1" / SESSION_SCRATCH_DIRNAME / "in-place-1" / "scratch.json"
    assert session_scratch.recorded_scratch(record) == scratch.parent  # the exact home child is nameable
    for plain in (_prepare(tmp_path, _Catalog(GRANTED), key="snap-1"),  # a granted copy's scratch and a full copy's
                  _prepare(tmp_path, _Catalog(GRANTED), access="full", key="snap-2")):  # keep the shared parent
        assert pathlib.Path(plain.scratch).parent.parent == test_environment.session_scratch_parent().resolve()


@POSIX
@pytest.mark.parametrize("case", ["too-long", "unwritable-home", "execution-around-it", "unreadable-git-probe",
                                  "marker-unwritable", "workspace-refused"])
def test_a_private_choice_that_fails_before_the_record_removes_its_own_names_and_tries_the_shared_parent_once(
        tmp_path, monkeypatch, case):
    home = qualifying_home(tmp_path, monkeypatch)
    execution = None
    if case == "too-long":
        monkeypatch.setattr(test_environment, "SUN_PATH", 104)
    elif case == "unwritable-home":
        if os.geteuid() == 0:
            pytest.skip("root writes anywhere: no unwritable home to refuse")
        os.chmod(home, 0o500)  # the decision still accepts it (it only reads); the allocator cannot make its child
    elif case == "execution-around-it":
        execution = home  # an execution root around the child would overlap it
    elif case == "unreadable-git-probe":
        real_probe = test_environment.git_ancestor

        def unreadable(path):  # Python 3.10 ``Path.exists`` raises PermissionError on an unreadable home
            if pathlib.Path(path) == home:
                raise PermissionError("unreadable")
            return real_probe(path)

        monkeypatch.setattr(test_environment, "git_ancestor", unreadable)
    elif case == "marker-unwritable":
        original = test_environment.write_scratch_marker

        def refuse_in_the_home(path, nonce):
            if pathlib.Path(path).parent == home:
                raise PermissionError("no marker")
            return original(path, nonce)

        monkeypatch.setattr(test_environment, "write_scratch_marker", refuse_in_the_home)
    else:
        real_workspace = session_scratch._workspace

        def refuse_w(container, mode=0o777):
            if container.parent == home:
                raise PermissionError("no workspace")
            return real_workspace(container, mode)

        monkeypatch.setattr(session_scratch, "_workspace", refuse_w)
    try:
        shared = _prepare(tmp_path, _Catalog(GRANTED), access="full", key="in-place-1", private=True, execution=execution)
    finally:
        os.chmod(home, 0o700)
    assert shared.scratch and shared.limitation == "" and shared.roots == ()
    assert pathlib.Path(shared.scratch).parent.parent == test_environment.session_scratch_parent().resolve()
    assert private_children(home) == []  # nothing of the private attempt is left


@POSIX
@pytest.mark.parametrize("failing", ["rollback", "record"])
def test_a_failed_rollback_or_a_failed_record_never_turns_into_the_shared_fallback(tmp_path, monkeypatch, failing):
    home = qualifying_home(tmp_path, monkeypatch)
    if failing == "rollback":  # the private attempt fails AND its own names cannot be removed
        def no_workspace(*_args, **_kwargs):
            raise PermissionError("no w")

        def no_removal(*_args):
            raise session_scratch_allocation.ScratchRollbackFailed("cannot remove")

        monkeypatch.setattr(session_scratch, "_workspace", no_workspace)
        monkeypatch.setattr(session_scratch_allocation, "discard", no_removal)
    else:  # the record write fails after a complete private container
        def no_record(*_args, **_kwargs):
            raise OSError("no record")

        monkeypatch.setattr("ouroboros.utils.atomic_write_json", no_record)
    owned = _prepare(tmp_path, _Catalog(GRANTED), access="full", key="in-place-1", private=True)
    assert owned.scratch == "" and owned.limitation.startswith(workspace_preflight.SCRATCH_UNAVAILABLE)  # typed gap
    assert not any(test_environment.session_scratch_parent().iterdir())  # the shared parent was never tried
    assert len(private_children(home)) == (1 if failing == "rollback" else 0)  # a failed removal is left as it is


@POSIX
def test_an_unexpected_private_failure_is_not_a_placement_failure_and_never_falls_back(tmp_path, monkeypatch):
    """Only ``OSError``/``ValueError`` (a filesystem or validation failure) after exact rollback may try the shared
    parent; any other exception is a defect and propagates without touching it."""
    qualifying_home(tmp_path, monkeypatch)

    def defect(*_args, **_kwargs):
        raise RuntimeError("a defect, not a placement failure")

    monkeypatch.setattr(session_scratch, "_workspace", defect)
    with pytest.raises(RuntimeError, match="a defect"):  # outside the typed-gap set too: nothing hides a defect
        _prepare(tmp_path, _Catalog(GRANTED), access="full", key="in-place-1", private=True)
    assert not any(test_environment.session_scratch_parent().iterdir())  # the shared parent was never tried


@POSIX
@pytest.mark.parametrize("outcome", ["published", "unreadable"])
def test_a_record_write_that_failed_after_publication_or_cannot_be_read_back_keeps_the_container(
        tmp_path, monkeypatch, outcome):
    """Cleanup runs only when the record is proven unpublished: a late fsync or unreadable readback keeps it."""
    from ouroboros import utils

    home = qualifying_home(tmp_path, monkeypatch)
    real_write, real_read_text = utils.atomic_write_json, pathlib.Path.read_text

    def write_then_fail(path, row, **kwargs):
        if outcome == "published":
            real_write(path, row, **kwargs)
        raise OSError("late fsync failure")

    def unreadable_record(self, *args, **kwargs):
        if self.name == "scratch.json":
            raise PermissionError("record unreadable")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(utils, "atomic_write_json", write_then_fail)
    if outcome == "unreadable":
        monkeypatch.setattr(pathlib.Path, "read_text", unreadable_record)
    owned = _prepare(tmp_path, _Catalog(GRANTED), access="full", key="in-place-1", private=True)
    assert owned.scratch == "" and owned.limitation.startswith(workspace_preflight.SCRATCH_UNAVAILABLE)
    [kept] = private_children(home)
    assert (home / kept / "w").is_dir() and not any(test_environment.session_scratch_parent().iterdir())


@POSIX
def test_an_unreadable_record_stat_keeps_the_prior_durable_record_and_allocates_nothing(tmp_path, monkeypatch):
    """A generic ``lstat`` error on an existing ``scratch.json`` is never treated as absence."""
    home = qualifying_home(tmp_path, monkeypatch)
    first = _prepare(tmp_path, _Catalog(GRANTED), access="full", key="in-place-1", private=True)
    assert first.scratch and pathlib.Path(first.scratch).parent.parent == home
    record = (tmp_path / "data" / "task_drives" / "task-1" / SESSION_SCRATCH_DIRNAME / "in-place-1" / "scratch.json").resolve()
    before, [original_child], real_lstat = record.read_bytes(), private_children(home), os.lstat

    def fail_record_stat(path, *args, **kwargs):
        if pathlib.Path(path) == record:
            raise PermissionError("cannot stat durable record")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fail_record_stat)
    with pytest.raises(PermissionError, match="cannot stat durable record"):
        session_scratch_allocation.prepare_session_scratch(record, tmp_path / "copy", private=True)
    reopened = _prepare(tmp_path, _Catalog(GRANTED), access="full", key="in-place-1", private=True)
    assert reopened.scratch == "" and reopened.limitation.startswith(workspace_preflight.SCRATCH_UNAVAILABLE)
    assert "PermissionError" in reopened.limitation and record.read_bytes() == before
    assert private_children(home) == [original_child] and not any(test_environment.session_scratch_parent().iterdir())


def test_managed_discard_and_rollback_preserve_typed_work_domain_unsettled(tmp_path, monkeypatch):
    """An unconfirmed managed removal propagates ``WorkDomainUnsettled`` intact, never wrapped as rollback failure."""
    from ouroboros import work_domain

    observed = subprocess.CompletedProcess(["rm"], None, b"", b"unsettled")
    container = tmp_path / "staging" / "scratch" / "obs-12345678"

    def unsettled_remove(_path):
        raise work_domain.WorkDomainUnsettled("unconfirmed managed remove", observed)

    monkeypatch.setattr(work_domain, "kind", lambda _path: "")
    monkeypatch.setattr(work_domain, "remove", unsettled_remove)
    with pytest.raises(work_domain.WorkDomainUnsettled) as direct:
        session_scratch_allocation.discard(container, managed=True)
    assert not isinstance(direct.value, session_scratch_allocation.ScratchRollbackFailed) and direct.value.result is observed

    monkeypatch.setattr(work_domain, "managed", lambda: True)
    monkeypatch.setattr(work_domain, "staging_path", lambda *parts: str(tmp_path.joinpath("staging", *parts)))
    monkeypatch.setattr(session_scratch, "work_session_scratch", lambda _execution: container)
    monkeypatch.setattr(work_domain, "write_file", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("marker fail")))
    record = tmp_path / "owner" / "scratch.json"
    record.parent.mkdir(parents=True)
    with pytest.raises(work_domain.WorkDomainUnsettled) as rollback:
        session_scratch_allocation.prepare_session_scratch(record, tmp_path / "execution", private=False)
    assert not isinstance(rollback.value, session_scratch_allocation.ScratchRollbackFailed) and rollback.value.result is observed
    assert not record.exists() and not any(test_environment.session_scratch_parent().iterdir())


def test_an_unconfined_tool_policy_route_keeps_its_on_demand_behavior(tmp_path):
    """No filesystem fence confines its allowed shell, so a grant would change nothing: no field,
    no folders, no limitation (the confinement read decides relevance, never support)."""
    assert _prepare(tmp_path, _Catalog({**GRANTED, "writeMechanism": "tool_policy"})) == ServiceDirectories()
    assert not (tmp_path / "data").exists()
    assert _prepare(tmp_path, _Catalog({**GRANTED, "writeMechanism": "fs_sandbox"})).roots  # a fenced route


@pytest.mark.parametrize("linked", [
    "task_drives/task-1", "task_drives/task-1/session_scratch_owners/snap-1",
    "package-downloads/pip",
])
def test_a_link_never_turns_a_named_folder_into_a_broader_grant(tmp_path, linked):
    outside = tmp_path / "operator-home"
    outside.mkdir()
    link = tmp_path / "data" / linked
    link.parent.mkdir(parents=True, exist_ok=True)
    _symlink_or_skip(link, outside)
    grant = _prepare(tmp_path, _Catalog(GRANTED))
    assert grant.roots == () and grant.scratch == ""
    assert grant.limitation.startswith("service_directories_unavailable:") and "is not a real directory" in grant.limitation
    assert not any(outside.iterdir())  # nothing was made through the link


def test_a_folder_inside_a_git_tree_or_around_the_copy_grants_nothing(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    inside = session_service_directories(
        _Catalog(GRANTED), "route", access="workspace_write", mode="agent", data_root=repo / "data",
        drive_root=repo / "data", task_id="task-1", key="snap-1", execution_root=tmp_path / "copy")
    assert inside.roots == () and f"is inside the Git working tree {repo.resolve()}" in inside.limitation
    copy = tmp_path / "data" / "task_drives" / "task-1" / SESSION_SCRATCH_DIRNAME / "snap-1" / "copy"
    copy.mkdir(parents=True)
    around = _prepare(tmp_path, _Catalog(GRANTED), execution=copy)
    assert around.roots == () and "overlaps the execution tree" in around.limitation


@pytest.mark.parametrize("task_id, key", [("", "snap-1"), ("task-1", "a/b"),
                                          ("task-1", "..")])
def test_an_unowned_task_or_key_grants_nothing(tmp_path, task_id, key):
    grant = _prepare(tmp_path, _Catalog(GRANTED), task_id=task_id, key=key)
    assert grant.roots == () and grant.limitation.startswith("service_directories_unavailable:")
    assert not (tmp_path / "escape").exists() and not (tmp_path / "data" / "escape").exists()


def test_new_start_replaces_missing_scratch_but_never_adopts_a_replacement(tmp_path):
    first = _prepare(tmp_path, _Catalog(GRANTED))
    sibling = _prepare(tmp_path, _Catalog(GRANTED), key="sibling")
    other = _prepare(tmp_path, _Catalog(GRANTED), task_id="task-2")
    scratch = pathlib.Path(first.scratch)
    assert len({first.scratch, sibling.scratch, other.scratch}) == 3
    for root in first.roots:
        assert not (tmp_path / "data" / "task_drives").is_relative_to(root)
        assert not pathlib.Path(sibling.scratch).is_relative_to(root)
        assert not pathlib.Path(other.scratch).is_relative_to(root)
    scratch.rmdir()
    (scratch.parent / session_scratch.SCRATCH_MARKER).unlink()
    scratch.parent.rmdir()
    lost = _prepare(tmp_path, _Catalog(GRANTED))
    assert lost.roots and lost.scratch != first.scratch
    assert not scratch.exists()  # a new start allocates; exact retry never comes here
    replacement = pathlib.Path(lost.scratch).parent
    (replacement / "w").rmdir()
    (replacement / session_scratch.SCRATCH_MARKER).unlink()
    replacement.rmdir()
    _symlink_or_skip(replacement, pathlib.Path(sibling.scratch).parent)
    replaced = _prepare(tmp_path, _Catalog(GRANTED))
    assert replaced.roots == () and "not the recorded scratch" in replaced.limitation


@pytest.mark.parametrize("layout", ["direct", "headless", "nested"])
def test_existing_drive_settlement_retires_only_its_short_scratch(tmp_path, layout, request):
    from ouroboros import task_custody
    from ouroboros.maintenance_jobs import HOLD_EXAMPLE_CHARS
    from tests._shared import retire_synthetic_retention

    data = tmp_path / "data"
    first = _prepare(tmp_path, _Catalog(GRANTED))
    held = _prepare(tmp_path, _Catalog(GRANTED), key="snap-2")
    sibling = _prepare(tmp_path, _Catalog(GRANTED), task_id="task-2")
    drive = data / "task_drives" / "task-1"
    # Exercise the existing retirement decision, not a test-only cleanup entrypoint.
    assert task_custody.settle_child_drive(data, "task-1", drive, live=lambda _tid: True,
                                           admission_rollback=True)["status"] == "retained"
    assert pathlib.Path(first.scratch).exists()
    assert task_custody.settle_child_drive(data, "task-1", drive, live=lambda _tid: False,
                                           admission_rollback=True)["status"] == "removed"
    [retired] = (data / "state" / "custody_trash").iterdir()
    if layout != "direct":
        # The trash owner also receives these existing child layouts when the outer drive retires.
        destination = retired / ("data" if layout == "headless" else "data/task_drives/nested")
        destination.mkdir(parents=True)
        (retired / SESSION_SCRATCH_DIRNAME).rename(destination / SESSION_SCRATCH_DIRNAME)
    reason = "producer could not prove process exit"
    assert test_environment.retain_tree(held.scratch, reason)
    request.addfinalizer(lambda: retire_synthetic_retention(held.scratch, reason))
    # The producer's retention is never deleted, and no longer holds the custodied drive in the trash.
    report = task_custody.remove_custody_trash(data)
    assert (report["removed"], report["stuck"]) == (1, {}) and [hold["class"] for hold in report["holds"]] == ["producer_retained"]
    example = f"{pathlib.Path(held.scratch).parent}: {reason}"
    assert report["holds"][0]["example"] == example[:HOLD_EXAMPLE_CHARS]
    assert report["holds"][0]["count"] == 1
    assert not retired.exists() and not pathlib.Path(first.scratch).exists()
    assert (pathlib.Path(held.scratch) / test_environment.RETENTION_MARKER).is_file()
    assert pathlib.Path(sibling.scratch).is_dir()
    assert all(pathlib.Path(root).is_dir() for root in first.roots[1:])  # caches have a different lifetime
    assert retire_synthetic_retention(held.scratch, reason)


def test_unrelated_data_link_does_not_keep_a_retired_drive(tmp_path):
    from ouroboros import task_custody

    data = tmp_path / "data"
    retired = data / "state/custody_trash/task-1-retired"
    retired.mkdir(parents=True)
    outside = tmp_path / "unrelated"
    outside.mkdir()
    (outside / "keep.txt").write_text("untouched", encoding="utf-8")
    _symlink_or_skip(retired / "data", outside)
    assert task_custody.remove_custody_trash(data) == {"removed": 1, "stuck": {}, "holds": []}
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "untouched"


def test_partial_scratch_removal_keeps_its_nonce_and_retries_through_trash(tmp_path, monkeypatch):
    from ouroboros import task_custody

    grant = _prepare(tmp_path, _Catalog(GRANTED))
    workspace = pathlib.Path(grant.scratch)
    marker = workspace.parent / session_scratch.SCRATCH_MARKER
    nonce = marker.read_bytes()
    gone, busy = workspace / "removable.txt", workspace / "d18-partial-busy.txt"
    gone.write_bytes(b"disposable")
    busy.write_bytes(b"still on disk")
    sibling = pathlib.Path(_prepare(tmp_path, _Catalog(GRANTED), task_id="task-2").scratch) / "sibling.txt"
    sibling.write_bytes(b"another task")
    data = tmp_path / "data"
    drive = data / "task_drives/task-1"
    assert task_custody.settle_child_drive(data, "task-1", drive, live=lambda _tid: False,
                                          admission_rollback=True)["status"] == "removed"
    [retired] = (data / "state/custody_trash").iterdir()
    record = retired / SESSION_SCRATCH_DIRNAME / "snap-1/scratch.json"
    original = os.unlink

    def one_refusal(path, *args, **kwargs):
        # shutil supplies a relative entry plus dir_fd on POSIX, an absolute path on Windows.
        if pathlib.Path(path).name == busy.name:
            raise PermissionError("synthetic refusal on a single scratch file")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(os, "unlink", one_refusal)
        report = task_custody.remove_custody_trash(data)
    assert [hold["class"] for hold in report["holds"]] == ["removal_failed"] and report["stuck"]
    assert not gone.exists() and busy.read_bytes() == b"still on disk"  # partial, not a refused no-op
    assert marker.read_bytes() == nonce and session_scratch.recorded_scratch(record) == workspace.parent
    assert task_custody.remove_custody_trash(data) == {"removed": 1, "stuck": {}, "holds": []}
    assert not workspace.parent.exists() and not retired.exists()
    assert sibling.read_bytes() == b"another task"


@pytest.mark.parametrize("change", ["nonce", "container", "new_child", "after_marker"])
def test_scratch_final_phase_refuses_changed_proof_or_payload(tmp_path, monkeypatch, change):
    from ouroboros import force_remove, task_custody

    workspace = pathlib.Path(_prepare(tmp_path, _Catalog(GRANTED)).scratch)
    container = workspace.parent
    marker, newcomer = container / session_scratch.SCRATCH_MARKER, container / "new.txt"
    nonce = marker.read_bytes()
    other = (b"0" if nonce[0] != ord("0") else b"1") + nonce[1:]
    data = tmp_path / "data"
    assert task_custody.settle_child_drive(data, "task-1", data / "task_drives/task-1",
                                          live=lambda _tid: False, admission_rollback=True)["status"] == "removed"
    [retired] = (data / "state/custody_trash").iterdir()
    record = retired / SESSION_SCRATCH_DIRNAME / "snap-1/scratch.json"
    remove_child, rmdir = force_remove.force_remove_child, pathlib.Path.rmdir
    fired = []

    def after_payload(path, *, remove):
        remove_child(path, remove=remove)
        if path == workspace and change != "after_marker":
            fired.append(change)
            if change == "nonce":
                marker.write_bytes(other)
            elif change == "container":
                container.rename(container.with_name(container.name + "-old"))
                container.mkdir()
                marker.write_bytes(nonce)  # restoration at the same address is for a fresh proof, not this pass
            else:
                newcomer.write_bytes(b"new payload")

    def during_rmdir(path):
        if path == container and change == "after_marker":
            assert not marker.exists() and not list(container.iterdir())
            newcomer.write_bytes(b"new payload")
            fired.append(change)
        return rmdir(path)

    with monkeypatch.context() as fault:
        fault.setattr(force_remove, "force_remove_child", after_payload)
        fault.setattr(pathlib.Path, "rmdir", during_rmdir)
        report = task_custody.remove_custody_trash(data)
    assert fired == [change] and report["stuck"] and record.is_file()
    assert not workspace.exists()
    if change in ("new_child", "after_marker"):
        assert newcomer.read_bytes() == b"new payload"
    if change == "after_marker":
        assert not marker.exists()
        held = task_custody.remove_custody_trash(data)
        assert [hold["class"] for hold in held["holds"]] == ["identity_unverified"]
        assert newcomer.read_bytes() == b"new payload" and not marker.exists()
    else:
        assert marker.read_bytes() == (other if change == "nonce" else nonce)


def test_scratch_release_unlinks_a_container_child_link_without_touching_its_target(tmp_path):
    from ouroboros import task_custody

    workspace = pathlib.Path(_prepare(tmp_path, _Catalog(GRANTED)).scratch)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel").write_bytes(b"keep outside")
    _symlink_or_skip(workspace.parent / "linked-directory", outside)
    data = tmp_path / "data"
    assert task_custody.settle_child_drive(data, "task-1", data / "task_drives/task-1",
                                          live=lambda _tid: False, admission_rollback=True)["status"] == "removed"
    assert task_custody.remove_custody_trash(data)["removed"] == 1
    assert not workspace.parent.exists() and (outside / "sentinel").read_bytes() == b"keep outside"


def test_scratch_retries_one_permission_refusal_on_the_same_empty_shell(tmp_path, monkeypatch):
    from ouroboros import task_custody

    container = pathlib.Path(_prepare(tmp_path, _Catalog(GRANTED)).scratch).parent
    data = tmp_path / "data"
    assert task_custody.settle_child_drive(data, "task-1", data / "task_drives/task-1",
                                          live=lambda _tid: False, admission_rollback=True)["status"] == "removed"
    original = pathlib.Path.rmdir
    attempts = []

    def transient(path):
        if path == container:
            assert not list(container.iterdir())
            attempts.append(path)
            if len(attempts) == 1:
                raise PermissionError("synthetic transient rmdir refusal")
        return original(path)

    monkeypatch.setattr(pathlib.Path, "rmdir", transient)
    assert task_custody.remove_custody_trash(data) == {"removed": 1, "stuck": {}, "holds": []}
    assert attempts == [container, container] and not container.exists()


def test_replaced_short_directory_is_neither_granted_nor_deleted(tmp_path):
    """A real container under the recorded name without its nonce is never granted or deleted: its record
    alone moves into a held handoff entry (``identity_unverified``), and the retired drive itself goes."""
    from ouroboros import task_custody

    grant = _prepare(tmp_path, _Catalog(GRANTED))
    scratch = pathlib.Path(grant.scratch).parent
    displaced = scratch.with_name(scratch.name + "-original")
    scratch.rename(displaced)  # retain the inode so the new directory cannot reuse it
    scratch.mkdir()
    (scratch / "foreign.txt").write_text("not owned\n", encoding="utf-8")
    assert _prepare(tmp_path, _Catalog(GRANTED)).roots == ()
    data = tmp_path / "data"
    record = data / "task_drives/task-1" / SESSION_SCRATCH_DIRNAME / "snap-1/scratch.json"
    recorded = record.read_bytes()
    assert task_custody.settle_child_drive(data, "task-1", data / "task_drives/task-1",
                                           live=lambda _tid: False, admission_rollback=True)["status"] == "removed"
    report = task_custody.remove_custody_trash(data)
    assert (report["removed"], report["stuck"]) == (1, {})
    assert [hold["class"] for hold in report["holds"]] == ["identity_unverified"]
    [entry] = (data / "state/custody_trash").iterdir()
    assert entry.name.startswith("task-1+scratch-") and list(task_custody.remove_custody_trash(data)["held"]) == [entry.name]
    assert (entry / SESSION_SCRATCH_DIRNAME / "snap-1/scratch.json").read_bytes() == recorded
    assert (scratch / "foreign.txt").read_text(encoding="utf-8") == "not owned\n"
    assert displaced.is_dir()


@pytest.mark.parametrize("consumer", ["delegate", "reviewer"])
def test_real_bus_through_safe_test_uses_the_actual_short_grant(tmp_path, monkeypatch, consumer):
    """The previously failing AF_UNIX consumer, under the grant named in an ordinary start.
    No engine/OS-boundary claim: native qualification separately verifies the applied grant."""
    from ouroboros.test_evidence import evidence_directory
    from tests.test_delegate_continuation import _start

    monkeypatch.setattr(test_environment, "session_scratch_parent", _PLATFORM_TEMP_PARENT)
    if consumer == "delegate":
        request, payload, ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-socket",
                                              harness_row=GRANTED)
        assert payload["status"] == "started", payload
        drive = pathlib.Path(ctx.drive_root) / "task_drives" / ctx.task_id
    else:
        from ouroboros import review_checking as rc
        from ouroboros.subagents import delegated_run_shape

        author, data, source = _frozen_author(tmp_path)
        request = rc.session_checking(_Catalog(GRANTED), custody_drive=data, task_id="task-1", operation_id="socket",
                                      root=str(author), source=source, shape=delegated_run_shape(False, "workspace_write"),
                                      route_id="route")
        drive = data / "task_drives" / "task-1"
    scratch = pathlib.Path(request["execution"]["auxiliaryWritableRoots"][0])
    assert scratch.name == "w" and scratch.parent.parent == _PLATFORM_TEMP_PARENT().resolve()
    assert str(scratch) in request["instructions"] and scratch.parent.as_posix() not in request["execution"]["auxiliaryWritableRoots"]
    repo = pathlib.Path(__file__).resolve().parents[1]
    evidence = evidence_directory(repo)  # the outer safe_test's durable destination, not tmp_path
    command = [sys.executable, "-I", "-S", str(repo / "scripts/safe_test.py"), "--temp-parent", str(scratch),
               "--evidence-dir", str(evidence / "consumer"), "--timeout", "90", "--", suite_python(),
               "-m", "pytest", "-q", "-o", "addopts=", "tests/test_replay_membership_real_bus.py"]
    (evidence / "consumer-command.json").write_text(json.dumps(command), encoding="utf-8")
    (evidence / "start-request.json").write_text(json.dumps(request), encoding="utf-8")
    try:
        result = subprocess.run(command, cwd=repo, text=True, capture_output=True, timeout=120)
        (evidence / "stdout.txt").write_text(result.stdout, encoding="utf-8")
        (evidence / "stderr.txt").write_text(result.stderr, encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
        [run] = (evidence / "consumer").iterdir()
        record = json.loads((run / "result.json").read_text(encoding="utf-8"))
        assert record["returncode"] == 0 and pathlib.Path(record["scratch"]).parent == scratch
    finally:
        custody._CUSTODY.clear()
        session_scratch.release_session_scratch(drive)  # the delegate's record, in its task drive
        if consumer == "reviewer":  # the seat's record lives in the seat home (#2706)
            session_scratch.release_session_scratch(rc.seat_dir(data, "task-1", "socket"))


def test_the_facts_name_exactly_the_granted_places_and_a_limitation_as_one(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_preflight, "_host_tools", lambda: "tools observed")
    copy = tmp_path / "copy"
    folder = copy / "pkg"
    folder.mkdir(parents=True)
    data = tmp_path / "data"
    grant = _prepare(tmp_path, _Catalog(GRANTED), execution=copy)
    body = session_environment_facts(copy, data_root=data, body=True, write_root=folder, service=grant)
    assert f"({scratch_fact(launcher=True, granted=grant.scratch)});" in body
    assert f"pass --temp-parent {grant.scratch}, this run's disposable scratch" in body
    assert ("disposable process state (follow this run's execution binding for temporary files), since "
            f"this session writes only in {folder}, a folder of the copy") in body
    assert f"the scratch {grant.scratch} for disposable process state" in body
    for (_name, variable), root in zip(CACHES, grant.roots[1:]):
        assert f"{variable}={root}" in body
    assert "granted to this run" in body and "your harness may not permit writing it" not in body
    assert scratch_fact() not in body and scratch_fact(launcher=True) not in body  # no second, unpermitted place
    foreign = session_environment_facts(copy, data_root=data, service=grant)
    assert "safe_test" not in foreign and grant.scratch in foreign
    limited = session_environment_facts(copy, data_root=data, service=ServiceDirectories(
        limitation="auxiliary_roots_unsupported: fixture"))
    assert "your engine grants this run none (auxiliary_roots_unsupported: fixture)" in limited
    assert "report that limitation rather than widen access or work around it" in limited
    assert "your harness may not permit writing it" in limited and "granted to this run" not in limited
    failed = session_environment_facts(copy, data_root=data, service=ServiceDirectories(
        limitation=f"{SCRATCH_UNAVAILABLE}: fixture"))  # full access: the scratch failed, its cache rights did not
    assert "no disposable scratch could be made for this run" in failed
    assert "your full access reaches it" in failed and "your harness may not permit writing it" not in failed
    assert session_environment_facts(copy, data_root=data) == session_environment_facts(
        copy, data_root=data, service=ServiceDirectories())  # nothing negotiated: the facts as before


def test_a_managed_work_domain_is_not_told_of_this_computers_cache_unless_it_was_granted_its_own(tmp_path, monkeypatch):
    """The data root's cache is this computer's: a managed domain reaches only the caches granted to it, so a run with
    none (full access) is not pointed at the local path, while a grant still names its own folders."""
    data = tmp_path / "data"
    local = str(workspace_preflight.package_downloads_root(data))
    owned = ServiceDirectories(scratch=str(tmp_path / "w"))
    failed = ServiceDirectories(limitation=f"{SCRATCH_UNAVAILABLE}: fixture")
    granted = ServiceDirectories(roots=(str(tmp_path / "w"), *(str(tmp_path / "c" / name) for name, _v in CACHES)),
                                 scratch=str(tmp_path / "w"))
    probed, real = [], pathlib.Path.stat

    def probe(self, *args, **kwargs):
        probed.append(str(self))
        return real(self, *args, **kwargs)

    def unusable():
        raise DeploymentPolicyError("fixture")

    monkeypatch.setattr(pathlib.Path, "stat", probe)
    for managed in (lambda: True, unusable):  # an unusable policy assures no reach either
        monkeypatch.setattr(workspace_preflight.work_domain, "managed", managed)
        text = workspace_preflight.session_service_facts(owned, data)
        assert local not in text and "Shared download cache" not in text
        assert "none was granted to this run" in text
        assert f"the scratch {owned.scratch} for disposable" in text
        text = workspace_preflight.session_service_facts(failed, data)
        assert failed.limitation in text and "none was granted to this run" in text
        assert local not in text and "your full access reaches it" not in text
        named = workspace_preflight.session_service_facts(granted, data)
        assert "granted to this run; present" in named and local not in named
        assert all(f"{variable}={root}" in named for (_name, variable), root in zip(CACHES, granted.roots[1:]))
    assert local not in probed
    monkeypatch.setattr(workspace_preflight.work_domain, "managed", lambda: False)
    assert "granted to this run; present" in workspace_preflight.session_service_facts(granted, data)
    for service in (owned, failed, granted):
        assert local not in workspace_preflight.session_service_facts(service, data, remote=True)
    assert not probed  # a grant's recorded folders are its presence; a remote cache is never probed here
    unmanaged = workspace_preflight.session_service_facts(owned, data)
    assert "your full access reaches it" in unmanaged and f"UV_CACHE_DIR={local}" in unmanaged
    assert "created on first use" in unmanaged and probed == [local]


@pytest.mark.parametrize("unreadable_cache", [True, False], ids=["unreadable", "not-directory"])
def test_unusable_cache_does_not_obscure_a_scratch_allocation_failure(tmp_path, monkeypatch, unreadable_cache):
    monkeypatch.setattr(workspace_preflight, "_host_tools", lambda: "tools observed")
    data = tmp_path / "data"
    data.mkdir()
    (data / "task_drives").write_text("not a folder\n", encoding="utf-8")
    service = _prepare(tmp_path, _Catalog(GRANTED), access="full")
    assert preparation_failure(service.limitation) == SCRATCH_UNAVAILABLE
    cache, real = workspace_preflight.package_downloads_root(data), pathlib.Path.stat
    probed = []
    expected = "not readable here: PermissionError" if unreadable_cache else "not a directory"
    if not unreadable_cache:
        cache.write_text("not a directory\n", encoding="utf-8")

    def probe(self, *args, **kwargs):
        if self == cache:
            probed.append(self)
            if unreadable_cache:
                raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "stat", probe)
    facts = session_environment_facts(tmp_path / "copy", data_root=data, service=service)
    assert service.limitation in facts and "no disposable scratch could be made for this run" in facts
    assert f"- Download cache: {expected};" in facts and "PROJECT ENVIRONMENT facts unavailable" not in facts
    assert "your full access reaches it" not in facts and "UV_CACHE_DIR=" not in facts and probed == [cache]

    def unreadable(*_args, **_kwargs):
        raise OSError("the copy cannot be listed")

    monkeypatch.setattr(workspace_preflight, "_dependency_files", unreadable)  # now the fallback renders them
    facts = session_environment_facts(tmp_path / "copy", data_root=data, service=service)
    assert "PROJECT ENVIRONMENT facts unavailable (OSError: the copy cannot be listed)" in facts
    assert service.limitation in facts and f"- Download cache: {expected};" in facts
    assert "your full access reaches it" not in facts and "UV_CACHE_DIR=" not in facts and probed == [cache, cache]


# --------------------------------------------------------------------------- delegated starts

def test_a_supported_private_copy_start_sends_and_names_exactly_its_directories(tmp_path, monkeypatch):
    from tests.test_delegate_continuation import _start

    request, payload, ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-granted",
                                           prompt="Change and check it", harness_row=GRANTED)
    assert payload["status"] == "started", payload
    held = custody.replay(tmp_path)["run-granted"]
    data = tmp_path.resolve()  # this context's drive and canonical data root
    scratch = _scratch_for(data, ctx.task_id, held.snapshot_id)
    cache = data / PACKAGE_DOWNLOADS_DIRNAME
    roots = request["execution"]["auxiliaryWritableRoots"]
    assert roots == [str(scratch), *(str(cache / name) for name, _variable in CACHES)]
    assert all(pathlib.Path(root).is_dir() for root in roots)
    # The grant only extends the live execution; access, mode and the copy stay as they were.
    assert (request["access"], request["mode"]) == ("workspace_write", "agent")
    assert {key: request["execution"][key] for key in ("isolation", "delegated")} == {"isolation": "live",
                                                                                      "delegated": True}
    copy = pathlib.Path(request["execution"]["workspaceRoot"]).resolve()
    assert all(copy not in pathlib.Path(root).parents and pathlib.Path(root) not in copy.parents for root in roots)
    text = request["instructions"]
    binding = text.split("\n\nDELEGATED EXECUTION BINDING", 1)[1].split("\n\nPROJECT ENVIRONMENT", 1)[0]
    assert f"keep it outside every Git working tree (in {scratch}, this run's disposable scratch)" in binding
    assert f"the scratch {scratch} for disposable process state" in text
    for name, variable in CACHES:
        assert f"{variable}={cache / name}" in text
    assert scratch_fact() not in text  # the one scratch place named is the one the request permits
    # The exact bytes the engine received are the ones custody recorded before the POST.
    assert custody.invocation_record(tmp_path, held.invocation_id)["request"] == request


@pytest.mark.parametrize("row", [None, {"accessControl": {"auxiliaryWritableRoots": False}}],
                         ids=["engine-predates-row", "route-declines"])
def test_an_unsupported_route_starts_unchanged_and_hears_its_limitation(tmp_path, monkeypatch, row):
    from tests.test_delegate_continuation import _start

    request, payload, ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-plain", harness_row=row)
    assert payload["status"] == "started", payload
    assert (request["access"], request["mode"]) == ("workspace_write", "agent")
    assert set(request["execution"]) == {"isolation", "delegated", "workspaceRoot"}  # no unsupported field
    text = request["instructions"]
    assert "your engine grants this run none (auxiliary_roots_unsupported:" in text
    assert "report that limitation rather than widen access or work around it" in text
    assert f"keep it outside every Git working tree ({scratch_fact()})" in text  # the default place, as before
    assert not (tmp_path / "task_drives" / ctx.task_id / SESSION_SCRATCH_DIRNAME).exists()
    assert not (tmp_path / PACKAGE_DOWNLOADS_DIRNAME).exists()


@pytest.mark.parametrize("answer", ["resent", "found_accepted", "accepted_behind_its_error"])
def test_every_later_receipt_of_a_start_repeats_the_gap_it_recorded(tmp_path, monkeypatch, answer):
    """A starter may meet its start only later: replayed under its key, found already accepted, or accepted behind the
    error that answered its POST. The host could make the folders by then, yet nothing is prepared again and each
    receipt repeats the recorded code, as the unknown start's own pending receipt did first and a further retry of the
    bound start does."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests._delegate_start_shared import _start

    def lookup(_body, *, idempotency_key):
        reads.append(idempotency_key)
        return {"status": "found", "storeId": "fixture-store", "handle": {
            "jobId": "job-gap", "runId": "run-gap", "state": "running"}}

    reads, start = [], dict(acting=True, run_id="run-gap", harness_row=GRANTED)
    behind, code = answer == "accepted_behind_its_error", SERVICE_DIRECTORIES_UNAVAILABLE
    with monkeypatch.context() as full_disk:
        scratch_allocations(full_disk, made=False)
        request, payload, _ctx, _calls = _start(
            tmp_path, full_disk, **start, lookup=lookup if behind else None, start_error=ClaudexorUnavailable(
                "request_invalid" if behind else "daemon_unreachable", "fixture", status_code=400 if behind else 503))
    attempts = scratch_allocations(monkeypatch, made=True)
    token = payload["invocation_id" if behind else "pending_invocation_id"]
    if not behind:
        assert payload["service_gap"] == code, payload  # its outcome unknown, the start's own receipt already says it
        again, payload, _ctx, _calls = _start(tmp_path, monkeypatch, **start, start_kwargs={"retry_of": token},
                                              lookup=lookup if answer == "found_accepted" else None)
        assert again == (request if answer == "resent" else None), "its recorded bytes, or no second start"
    assert payload["status"] == "started" and payload["run_id"] == "run-gap", payload
    assert payload["service_gap"] == code and service_gaps(code)[0] in payload["note"], payload
    _request, bound, _ctx, calls = _start(tmp_path, monkeypatch, **start, start_kwargs={"retry_of": token})
    assert (bound["reason"], bound["service_gap"], calls) == ("invocation_already_started", code, [])
    assert attempts == [] and reads == ([] if answer == "resent" else [token])


def test_a_start_left_pending_names_its_gap_while_no_run_is_bound(tmp_path, monkeypatch):
    """A queued handle that names no run leaves its start pending, and so does a retry whose lookup the engine answers
    with no run to bind: each of these receipts already names the code the start recorded, while nothing is sent or
    prepared again."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests._delegate_start_shared import _start

    def lookup(_body, *, idempotency_key):  # the engine answers for this start, yet binds no run to it
        reads.append(idempotency_key)
        raise ClaudexorUnavailable("request_invalid", "fixture", status_code=409)

    reads, attempts, start = [], scratch_allocations(monkeypatch, made=False), dict(acting=True, harness_row=GRANTED)
    _request, queued, _ctx, _calls = _start(tmp_path, monkeypatch, **start, run_id="")
    token = queued["pending_invocation_id"]
    _request, unbound, _ctx, calls = _start(tmp_path, monkeypatch, **start, run_id="run-gap", lookup=lookup,
                                            start_kwargs={"retry_of": token})
    assert (queued["reason"], unbound["reason"], unbound["pending_invocation_id"]) == (
        "queued_without_run_id", "accepted_start_refused", token), unbound
    assert queued["service_gap"] == unbound["service_gap"] == SERVICE_DIRECTORIES_UNAVAILABLE
    assert (calls, reads, len(attempts)) == ([], [token], 1)
    root = custody.custody_root(_ctx)  # the pending record a restarted caller reads says it too, from either reader
    for rows in (None, custody.custody_rows(root)):
        assert [row["service_gap"] for row in custody.pending_invocations(root, rows)] == [
            SERVICE_DIRECTORIES_UNAVAILABLE]

    def no_engine(*_a, **_k):
        raise ClaudexorUnavailable("daemon_unreachable", "fixture")

    monkeypatch.setattr("ouroboros.execution_domain.start_engine", no_engine)
    _request, away, _ctx, _calls = _start(tmp_path, monkeypatch, **start, run_id="run-gap",
                                          start_kwargs={"retry_of": token})
    assert (away["pending_invocation_id"], away["service_gap"]) == (token, SERVICE_DIRECTORIES_UNAVAILABLE), away


def test_a_readonly_start_negotiates_nothing(tmp_path, monkeypatch):
    from tests.test_delegate_continuation import _start

    _select_transport_access(monkeypatch, "readonly")
    request, payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=False, run_id="run-read",
                                            harness_row=GRANTED)
    assert payload["status"] == "started", payload
    assert (request["access"], request["mode"]) == ("readonly", "ask") and "execution" not in request
    assert "auxiliaryWritableRoots" not in json.dumps(request) and "grants this run" not in request["instructions"]
    assert not list(tmp_path.glob(f"task_drives/*/{SESSION_SCRATCH_DIRNAME}"))
    assert not (tmp_path / PACKAGE_DOWNLOADS_DIRNAME).exists()


def test_an_exact_retry_replays_the_recorded_roots_and_prepares_nothing(tmp_path, monkeypatch):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests.test_delegate_continuation import _start

    original, unknown, _ctx, _calls = _start(
        tmp_path, monkeypatch, acting=True, run_id="run-retry", prompt="Change and check it", harness_row=GRANTED,
        start_error=ClaudexorUnavailable("daemon_unreachable", "connection reset", status_code=503))
    roots = original["execution"]["auxiliaryWritableRoots"]
    assert unknown.get("pending_invocation_id"), unknown

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a retry replays its recorded request; it never prepares directories again")

    monkeypatch.setattr(workspace_preflight, "session_service_directories", forbidden)
    monkeypatch.setattr(workspace_preflight, "_owned_directory", forbidden)
    monkeypatch.setattr(workspace_preflight, "_session_scratch", forbidden)
    # The recorded scratch may have been retired before a late retry; no new path replaces it.
    pathlib.Path(roots[0]).rmdir()
    # Even with the route no longer negotiating, the replay sends the recorded bytes exactly.
    retry, payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-retry",
                                          prompt="Change and check it",
                                          start_kwargs={"retry_of": unknown["pending_invocation_id"]})
    assert payload["status"] == "started", payload
    assert retry == original and retry["execution"]["auxiliaryWritableRoots"] == roots
    # Persistence canonicalizes object-key order; every value and ordered root remains exact.
    assert json.dumps(retry, ensure_ascii=False, sort_keys=True).encode() == json.dumps(original, ensure_ascii=False, sort_keys=True).encode()
    assert not pathlib.Path(roots[0]).exists()


def test_a_continuation_binds_the_rights_of_its_own_start(tmp_path, monkeypatch):
    from tests.test_delegate_continuation import _settle, _start

    first, _payload, ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-first",
                                          harness_row=GRANTED)
    _settle(tmp_path, "run-first", ctx.task_id)
    # Same tree (the predecessor was never captured, so its checkout is still there), still negotiated:
    # this start grants again the scratch of the snapshot it runs in.
    same, payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-next", harness_row=GRANTED,
                                         start_kwargs={"continue_from": "run-first"})
    assert payload["continuation"]["workspace"] == "same_snapshot" and same["continueFrom"] == "run-first"
    assert same["execution"]["auxiliaryWritableRoots"] == first["execution"]["auxiliaryWritableRoots"]
    _settle(tmp_path, "run-next", ctx.task_id)
    # The route stopped negotiating: the continuation's own whole execution carries no grant, which
    # revokes it (only an execution object omitted altogether keeps the predecessor's).
    revoked, payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-third",
                                            start_kwargs={"continue_from": "run-next"})
    assert payload["status"] == "started", payload
    assert revoked["continueFrom"] == "run-next" and revoked["execution"]["isolation"] == "live"
    assert "auxiliaryWritableRoots" not in revoked["execution"]
    assert "your engine grants this run none (auxiliary_roots_unsupported:" in revoked["instructions"]
    _settle(tmp_path, "run-third", ctx.task_id)
    # A read-only continuation prepares nothing and replaces the old execution,
    # rather than inheriting its live geometry or auxiliary writable roots.
    reader, payload, _ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-reader",
                                           access="readonly", harness_row=GRANTED,
                                           start_kwargs={"continue_from": "run-third"})
    assert payload["status"] == "started", payload
    assert (reader["access"], reader["mode"]) == ("readonly", "ask")
    assert reader["execution"] == {
        "isolation": "envelope", "delegated": False, "auxiliaryWritableRoots": []}


def test_scratch_is_never_captured_retained_or_released_with_the_copy(tmp_path, monkeypatch):
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from tests.test_delegate_continuation import _settle, _start

    request, _payload, ctx, _calls = _start(tmp_path, monkeypatch, acting=True, run_id="run-scratch",
                                            harness_row=GRANTED)
    copy = pathlib.Path(request["execution"]["workspaceRoot"])
    scratch = pathlib.Path(request["execution"]["auxiliaryWritableRoots"][0])
    (scratch / "env").mkdir()
    (scratch / "env" / "marker.txt").write_text("environment\n", encoding="utf-8")
    (copy / "product.txt").write_text("work\n", encoding="utf-8")
    (copy / ".review-evidence").mkdir()
    (copy / ".review-evidence" / "check.log").write_text("passed\n", encoding="utf-8")
    _settle(tmp_path, "run-scratch", ctx.task_id)
    try:
        block = capture_terminal_patch_for_drive(tmp_path, custody.replay(tmp_path)["run-scratch"])
    finally:
        custody._CUSTODY.clear()
    assert block["status"] == "ready_with_changes", block
    patch = pathlib.Path(block["patch_artifact"]).read_text(encoding="utf-8")
    assert "product.txt" in patch and "check.log" not in patch and "marker.txt" not in patch
    assert [row["path"] for row in block["named_evidence"]["files"]] == [".review-evidence/check.log"]
    assert str(scratch) not in json.dumps(block)
    # The copy's checkout went with its saved capture; the scratch has its own lifetime.
    assert block["checkout_released"] is True and not copy.exists()
    assert (scratch / "env" / "marker.txt").read_text(encoding="utf-8") == "environment\n"


def test_a_folder_session_gets_a_legal_environment_place_without_its_source(tmp_path, monkeypatch):
    from ouroboros.subagent_worktrees import find_execution_snapshot
    from tests import test_investigation_start_roots as roots_suite

    _negotiate(monkeypatch, roots_suite.Engine)
    project, folder = roots_suite._project(tmp_path)
    ctx, engine, start = roots_suite._consumer(tmp_path, monkeypatch, "workspace_write", workspace=folder)
    result = start()
    assert result["status"] == "started", result
    [request] = engine.starts
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    custody._CUSTODY.clear()
    clone = pathlib.Path(find_execution_snapshot(held.snapshot_id)["path"]).resolve()
    start_folder = clone / "pkg" / "component"
    scratch = _scratch_for(pathlib.Path(ctx.drive_root).resolve(), "child", held.snapshot_id)
    granted = [pathlib.Path(root) for root in request["execution"]["auxiliaryWritableRoots"]]
    assert granted[0] == scratch and scratch.is_dir()
    for root in granted:  # never the copy, its folder, the live project or anything around them
        for tree in (clone, start_folder, project.resolve(), folder.resolve()):
            assert root != tree and tree not in root.parents and root not in tree.parents
    text = request["instructions"]
    assert f"in {scratch}, this run's disposable scratch" in text
    assert "follow this run's execution binding for temporary files" in text
    assert f"session writes only in {start_folder}, a folder of the copy" in text
    assert "safe_test" not in text  # a foreign project is sent to no launcher of the body
    assert pathlib.Path(request["execution"]["workspaceRoot"]).resolve() == start_folder


def test_full_access_names_its_owned_disposable_scratch_and_sends_no_grant(tmp_path, monkeypatch):
    from ouroboros.delegate_start_instructions import DISPOSABLE_SCRATCH
    from tests import test_investigation_start_roots as roots_suite

    _negotiate(monkeypatch, roots_suite.Engine)
    _project, folder = roots_suite._project(tmp_path)
    ctx, engine, start = roots_suite._consumer(tmp_path, monkeypatch, "full", workspace=folder)
    result = start()
    assert result["status"] == "started", result
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    custody._CUSTODY.clear()
    [request] = engine.starts
    assert request["access"] == "full" and set(request["execution"]) == {"isolation", "delegated", "workspaceRoot"}
    assert engine.grants == [str(folder)]  # the existing full-access trust, unchanged: nothing more is sent
    scratch = _scratch_for(pathlib.Path(ctx.drive_root).resolve(), "child", held.snapshot_id)
    text = request["instructions"]
    assert scratch.is_dir() and not any(scratch.iterdir())
    # Declared before use: where it is, that it is disposable, who removes it, what does not come back.
    assert f"in {scratch}, this run's disposable scratch" in text
    assert "follow this run's execution binding for temporary files" in text
    assert f"no engine grant is sent, since full access already reaches it: the scratch {scratch} for" in text
    assert DISPOSABLE_SCRATCH in text and "your full access reaches it" in text
    assert "grants this run" not in text and scratch_fact() not in text


def test_a_payload_copy_negotiates_nothing_and_stays_pure(tmp_path, monkeypatch):
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw
    from ouroboros.tools.delegate_integration import payload_content_hash
    from tests.test_delegated_skill_payload import _exact_payload_start, _StartStub
    from tests.test_payload_skill_contract import _payload_world

    class _Negotiating(_StartStub):
        def agent_capabilities(self):
            body = super().agent_capabilities()
            body["harnesses"][0].update(GRANTED)
            return body

    ctx, _head, skill = _payload_world(tmp_path, monkeypatch, "shared")
    seen: dict = {}
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Negotiating(seen))
    delegate._CUSTODY.clear()
    try:
        payload = json.loads(_exact_payload_start(ctx, "edit the skill", root="skill_payload", bucket="external",
                                                  skill_name="alpha"))
        assert payload["status"] == "started", payload
        request = seen["request"]
        assert "auxiliaryWritableRoots" not in json.dumps(request) and "grants this run" not in request["instructions"]
        assert not list(pathlib.Path(ctx.drive_root).glob(f"task_drives/*/{SESSION_SCRATCH_DIRNAME}"))
        assert payload_content_hash(pathlib.Path(request["scope"]["root"])) == payload_content_hash(skill)
    finally:
        delegate._CUSTODY.clear()


# --------------------------------------------------------------------------- writable reviewer seats

def _frozen_author(tmp_path):
    from ouroboros import review_checking as rc

    author = tmp_path / "author"
    author.mkdir()
    (author / "pyproject.toml").write_text('[project]\nname = "fixture"\nversion = "1"\n', encoding="utf-8")
    for args in (("init", "-q"), ("add", "-A"), ("-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "seed")):
        subprocess.run(["git", *args], cwd=author, check=True, capture_output=True)
    data = tmp_path / "data"
    return author, data, rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_WORKTREE)


def test_a_supported_writable_seat_sends_names_and_sizes_exactly_its_directories(tmp_path):
    from ouroboros import review_checking as rc
    from ouroboros.review_execution import SessionInvocation
    from ouroboros.review_session_preparation import prepare_review_session_request
    from ouroboros.subagents import delegated_run_shape

    author, data, source = _frozen_author(tmp_path)
    shape = delegated_run_shape(False, "workspace_write")
    binding = rc.session_checking(_Catalog(GRANTED), custody_drive=data, task_id="task-1", operation_id="op-1",
                                  root=str(author), source=source, shape=shape, route_id="route")
    scratch, record = _seat_scratch_for(data.resolve(), "task-1", "op-1")
    assert not (data / "task_drives").exists() and not (data / "state" / "session_scratch").exists()
    cache = data.resolve() / PACKAGE_DOWNLOADS_DIRNAME
    execution = binding["execution"]
    assert execution["auxiliaryWritableRoots"] == [str(scratch), *(str(cache / name) for name, _v in CACHES)]
    area = pathlib.Path(execution["workspaceRoot"])
    text = binding["instructions"]
    assert f"goes outside every Git working tree (in {scratch}, this run's disposable scratch)" in text
    # The copy is a linked worktree: its changes are evidence, so no environment goes inside it.
    assert (f"in {scratch}, this run's disposable scratch, never inside this copy, since its changes are "
            "retained as evidence") in text and ".gitignore ignores it" not in text
    assert "linked worktree of its repository: branches, tags, stash and Git config are the author's" in text
    assert f"UV_CACHE_DIR={cache / 'uv'}" in text and "granted to this run" in text
    # The request is prepared and measured with the final instructions and the grant in it.
    delivery: dict = {}
    invocation = SessionInvocation(task_id="task-1", surface="multi_model_review", slot_id="t1", timeout_sec=60.0,
                                   access="workspace_write", source_delivery=delivery)
    route = SimpleNamespace(route_id="route", model="fixture-model", effort="low", profile_id="")
    request = prepare_review_session_request(invocation, route, prompt="review", root=str(author), thread_id="",
                                             schema_asked=False, shape=shape, execution=execution,
                                             instructions=binding["instructions"],
                                             input_limit={"prompt_budget": 10 ** 6})
    assert request["execution"] == execution and request["instructions"] == binding["instructions"]
    assert delivery["input_limit"]["prompt_chars"] == len("review") + len(binding["instructions"])
    assert delivery["first_send_bytes"] == len(json.dumps(request, ensure_ascii=False).encode("utf-8"))
    # Its evidence is the copy's named folder; the scratch is never retained, and it goes with the copy:
    # its record is handed to the custody trash, whose remover deletes it off the serving process.
    (scratch / "pip-tmp").write_text("disposable\n", encoding="utf-8")
    (area / ".review-evidence").mkdir()
    (area / ".review-evidence" / "check.log").write_text("passed\n", encoding="utf-8")
    receipt = rc.capture_seat_evidence(data, "task-1", "op-1")
    assert receipt["status"] == "retained", receipt
    assert [row["path"] for row in receipt["named_evidence"]] == [".review-evidence/check.log"]
    assert str(scratch) not in json.dumps(receipt) and not area.exists()
    assert (scratch / "pip-tmp").read_text(encoding="utf-8") == "disposable\n" and not record.exists()
    released_files_go()
    [entry] = (data / "state" / "custody_trash").iterdir()
    assert entry.name.startswith("task-1+scratch-")
    from ouroboros.task_custody import remove_custody_trash
    assert remove_custody_trash(data)["removed"] == 1 and not scratch.exists()


@pytest.mark.parametrize("row", [None, {"accessControl": {"auxiliaryWritableRoots": False}}],
                         ids=["engine-predates-row", "route-declines"])
def test_unsupported_seats_keep_their_request_and_rights(tmp_path, row):
    from ouroboros import review_checking as rc
    from ouroboros.subagents import delegated_run_shape

    author, data, source = _frozen_author(tmp_path)
    binding = rc.session_checking(_Catalog(row), custody_drive=data, task_id="task-1", operation_id="op-1",
                                  root=str(author), source=source, shape=delegated_run_shape(False, "workspace_write"),
                                  route_id="route")
    area = rc.seat_dir(data, "task-1", "op-1") / "area.noindex"
    assert binding["execution"] == {"isolation": "live", "delegated": True, "workspaceRoot": str(area)}
    text = binding["instructions"]
    assert "your engine grants this run none (auxiliary_roots_unsupported:" in text
    assert "granted to this run" not in text and f"({scratch_fact()})" in text
    assert not list(data.glob(f"task_drives/*/{SESSION_SCRATCH_DIRNAME}"))
    assert not list(data.glob(f"state/review_checkouts/seats/*/{SESSION_SCRATCH_DIRNAME}"))
    assert not (data / PACKAGE_DOWNLOADS_DIRNAME).exists()
    rc.capture_seat_evidence(data, "task-1", "op-1")


def test_a_full_access_seat_owns_named_disposable_scratch_that_its_evidence_never_carries(tmp_path):
    from ouroboros import review_checking as rc
    from ouroboros.delegate_start_instructions import DISPOSABLE_SCRATCH
    from ouroboros.subagents import delegated_run_shape

    author, data, source = _frozen_author(tmp_path)
    gateway = _Catalog(GRANTED)
    gateway.ensure_full_access = lambda root: None
    binding = rc.session_checking(gateway, custody_drive=data, task_id="task-1", operation_id="op-1",
                                  root=str(author), source=source, shape=delegated_run_shape(False, "full"),
                                  route_id="route")
    area = rc.seat_dir(data, "task-1", "op-1") / "area.noindex"
    assert binding["execution"] == {"isolation": "live", "delegated": True, "workspaceRoot": str(area)}
    assert gateway.reads == 0  # nothing to negotiate at full access
    scratch, record = _seat_scratch_for(data.resolve(), "task-1", "op-1")
    text = binding["instructions"]
    assert f"goes outside every Git working tree (in {scratch}, this run's disposable scratch)" in text
    assert f"in {scratch}, this run's disposable scratch, never inside this copy" in text
    assert DISPOSABLE_SCRATCH in text and "granted to this run" not in text and scratch_fact() not in text
    assert not (data / PACKAGE_DOWNLOADS_DIRNAME).exists()
    (scratch / "venv-marker").write_text("disposable\n", encoding="utf-8")
    (area / ".review-evidence").mkdir()
    (area / ".review-evidence" / "check.log").write_text("passed\n", encoding="utf-8")
    receipt = rc.capture_seat_evidence(data, "task-1", "op-1")
    assert receipt["status"] == "retained" and str(scratch) not in json.dumps(receipt), receipt
    assert (scratch / "venv-marker").is_file() and not record.exists()  # handed to the trash with the copy


def test_a_thread_seat_claims_no_grant_its_turns_cannot_carry(tmp_path):
    from ouroboros.review_session_preparation import seat_service_directories
    from ouroboros.review_thread_continuity import start_review_thread_turn
    from ouroboros.subagents import delegated_run_shape

    catalog = _Catalog(GRANTED)
    thread = seat_service_directories(catalog, "route", delegated_run_shape(False, "workspace_write"), tmp_path,
                                      "task-1", "op-1", str(tmp_path / "area"), "plan_review:seat")
    assert thread.roots == () and thread.limitation.startswith("thread_turns_carry_no_grant:")
    assert seat_service_directories(catalog, "route", delegated_run_shape(False, "full"), tmp_path, "task-1",
                                    "op-1", str(tmp_path / "area"), "plan_review:seat") == ServiceDirectories()
    assert catalog.reads == 0 and not (tmp_path / "task_drives").exists()
    sent = start_review_thread_turn(SimpleNamespace(start_thread_turn=lambda _tid, body, **_kw: body), "thread-1", {
        "prompt": "p", "execution": {"isolation": "live", "auxiliaryWritableRoots": ["/fixture"]}},
        idempotency_key="key")
    assert sent["execution"] == {"isolation": "live"}  # a turn carries geometry only
