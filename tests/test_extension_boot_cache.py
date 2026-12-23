"""Reusable imports and explicitly declared catalog inputs across reload/boot."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from ouroboros import extension_import_staging as staging, extension_loader as loader
from ouroboros.skill_loader import find_skill, save_review_state, SkillReviewState, skill_state_dir
from tests._extension_loader_shared import (
    _prepare_extension, _mark_isolated_deps_installed,
    _clear_loader_state,  # noqa: F401
)


@pytest.mark.parametrize("isolated", [False, True], ids=["import", "catalog"])
def test_ordinary_load_lease_covers_validation_and_publication(tmp_path, monkeypatch, isolated):
    from ouroboros import extension_process_runner as runner
    from ouroboros.extension_registry_state import live_skill_replacement_guard

    skill, repo, drive = _prepare_extension(
        tmp_path, "leased_load", "def register(api): pass\n", [],
        extra_frontmatter="dependencies: [dummy_pkg]\n" if isolated else "",
    )
    if isolated:
        _mark_isolated_deps_installed(drive, skill)
    observations = []

    def observe(owner, method):
        original = getattr(owner, method)

        def check(*args, **kwargs):
            with live_skill_replacement_guard(drive, skill.name) as refusal:
                observations.append((method, refusal))
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, method, check)

    observe(loader, "compute_content_hash")
    observe(runner if isolated else loader, "catalog_extension_surfaces" if isolated else "_stage_extension_import_tree")
    observe(loader.PluginAPIImpl, "_publish_registrations")
    assert loader.reconcile_extension(skill.name, drive, lambda: {}, repo_path=str(repo))["action"] == "extension_loaded"
    assert len(observations) == 3 and all(refusal == "skill_in_use" for _, refusal in observations), observations
    # The same thread's exclusive replacement may still do a synchronous reload (including the real catalog child).
    loader.unload_extension(skill.name)
    with live_skill_replacement_guard(drive, skill.name) as refusal:
        assert not refusal
        assert loader.load_extension(skill, lambda: {}, drive_root=drive, repo_path=str(repo)) is None


def test_ordinary_reload_defers_without_unpublishing_or_caching_a_failure(tmp_path):
    from ouroboros.extension_registry_state import live_publication, live_skill_replacement_guard

    skill, repo, drive = _prepare_extension(tmp_path, "busy_load", "def register(api): pass\n", [])

    def load():
        return loader.reconcile_extension(skill.name, drive, lambda: {}, repo_path=str(repo), retry_load_error=True)

    assert load()["action"] == "extension_loaded"
    published = live_publication(skill.name)
    assert published
    with live_skill_replacement_guard(drive, skill.name) as refusal, ThreadPoolExecutor(max_workers=1) as pool:
        assert not refusal
        assert pool.submit(load).result(timeout=4)["action"] == "extension_reload_pending"
        attempted = pool.submit(loader.load_extension, skill, lambda: {}, drive_root=drive, repo_path=str(repo))
        assert attempted.result(timeout=4) == "skill_replacement_in_progress"
        assert live_publication(skill.name) == published
        assert skill.name not in loader._load_failures
    assert load()["action"] == "extension_already_live"


def test_reload_rediscovers_after_a_landing_between_snapshot_and_load(tmp_path, monkeypatch):
    from ouroboros import skill_install_record
    from ouroboros.extension_registry_state import live_publication, live_skill_replacement_guard

    skill, repo, drive = _prepare_extension(tmp_path, "late_landing", "def register(api): pass\n", [])
    capture = skill_install_record.read_skill_activation_projection

    def capture_before_landing(root, discover):
        snapshot = capture(root, discover)
        with live_skill_replacement_guard(root, skill.name) as refusal:
            assert not refusal
            journal = skill_install_record.activation_journal_path(root, skill.name)
            journal.parent.mkdir(parents=True)
            journal.write_text("{}", encoding="utf-8")
            (skill.skill_dir / "plugin.py").write_text("def register(api): return None\n", encoding="utf-8")
            current = find_skill(root, skill.name, repo_path=str(repo))
            save_review_state(root, skill.name, SkillReviewState(status="pass", content_hash=current.content_hash))
            journal.unlink()
        return snapshot

    monkeypatch.setattr(skill_install_record, "read_skill_activation_projection", capture_before_landing)
    assert loader.reload_all(drive, lambda: {}, repo_path=str(repo)) == {skill.name: None}
    published = live_publication(skill.name)
    assert published and published["content_hash"] != skill.content_hash


@pytest.mark.parametrize("observation_gap", [True, False], ids=["directory-moving", "ordinary-error"])
def test_generation_adoption_retries_only_a_pre_reload_observation_gap(tmp_path, monkeypatch, observation_gap):
    from ouroboros import extension_reconcile_queue as queue, skill_install_record

    skill, repo, drive = _prepare_extension(tmp_path, "adopt_retry", "def register(api): pass\n", [])
    assert loader.reload_all(drive, lambda: {}, repo_path=str(repo)) == {skill.name: None}
    published = queue.publish_extension_generation(drive)
    loader.unload_extension(skill.name)
    monkeypatch.setattr("ouroboros.extension_companion.is_server_process", lambda: False)

    def adopt():
        return queue.adopt_published_extension_generation(drive, lambda: {}, repo_path=str(repo))

    with monkeypatch.context() as failing:
        if observation_gap:
            readings = iter((1, 2, 3, 4))
            failing.setattr(skill_install_record, "activation_directory_revision", lambda _: (next(readings),))
            assert adopt()["action"] == "activation_observation_deferred"
        else:
            def unexpected(*_a, **_kw):
                raise RuntimeError("ordinary reload error")

            failing.setattr(loader, "reload_all", unexpected)
            with pytest.raises(RuntimeError, match="ordinary reload error"):
                adopt()
    assert loader._extensions.get(skill.name) is None
    assert queue.published_extension_generation(drive) == published
    outcome = adopt()
    if observation_gap:
        assert outcome["action"] == "reloaded" and outcome["converged"]
        assert skill.name in loader._extensions
    else:
        assert outcome["action"] == "already_adopted"
        assert skill.name not in loader._extensions


def test_import_tree_reused_and_invalidated_by_code_and_dependencies(tmp_path, monkeypatch):
    skill, repo, drive = _prepare_extension(tmp_path, "reuse", "def register(api): pass\n", [])
    copies, removals = [], []
    copytree, rmtree = staging.shutil.copytree, staging.shutil.rmtree
    monkeypatch.setattr(staging.shutil, "copytree", lambda *a, **kw: (copies.append(a), copytree(*a, **kw))[1])
    monkeypatch.setattr(staging.shutil, "rmtree", lambda *a, **kw: (removals.append(a), rmtree(*a, **kw))[1])

    def reload():
        assert loader.reload_all(drive, lambda: {}, repo_path=str(repo)) == {"reuse": None}
        return pathlib.Path(loader._extensions["reuse"].import_root)

    first = reload()
    assert len(copies) == 1
    assert first.name.startswith("sha256-") and len(first.name) == 71
    # An empty trusted domain still requires the checked-byte identity variant.
    from ouroboros import deployment_policy
    with monkeypatch.context() as trusted:
        trusted.setattr(deployment_policy, "trusted_extensions", lambda: {})
        assert staging.extension_import_identity(skill) != first.name
    loader.unload_extension("reuse")  # a fresh process starts with empty registries too
    copies.clear()
    assert reload() == first
    assert copies == removals == []
    assert reload() == first
    assert copies == removals == []

    env = skill.skill_dir / ".ouroboros_env"
    env.mkdir()
    (env / "fingerprint.json").write_text('{"installed": "changed"}', encoding="utf-8")
    second = reload()
    assert second != first and len(copies) == 1
    (skill.skill_dir / "plugin.py").write_text("def register(api): return None\n", encoding="utf-8")
    changed = find_skill(drive, "reuse", repo_path=str(repo))
    # Cache never lends review authority to changed bytes.
    assert loader.reload_all(drive, lambda: {}, repo_path=str(repo))["reuse"] is not None
    save_review_state(drive, "reuse", SkillReviewState(status="pass", content_hash=changed.content_hash))
    assert reload() not in (first, second)
    assert len(copies) == 2


def _landed(skill, repo, drive, body: str):
    """A new version of ``skill`` with its review, as an update leaves it."""
    (skill.skill_dir / "plugin.py").write_text(body, encoding="utf-8")
    current = find_skill(drive, skill.name, repo_path=str(repo))
    save_review_state(drive, skill.name, SkillReviewState(status="pass", content_hash=current.content_hash))
    return current


def test_a_running_generation_leaves_no_file_of_its_own_and_keeps_every_copy(tmp_path, monkeypatch):
    """A process that loaded the earlier version still imports from its copy after an update: no load, reload or
    unload removes one, whoever is alive, and none writes a file of its process beside the shared bytes."""
    monkeypatch.setattr("ouroboros.platform_layer.pid_is_alive", lambda _pid: False)
    skill, repo, drive = _prepare_extension(
        tmp_path, "held", "def register(api):\n    api.register_tool('late', _late, description='', schema={})\n"
        "def _late(ctx):\n    from . import sibling\n    return sibling.VALUE\n", ["tool"])
    (skill.skill_dir / "sibling.py").write_text("VALUE = 'first'\n", encoding="utf-8")
    skill = _landed(skill, repo, drive, (skill.skill_dir / "plugin.py").read_text(encoding="utf-8"))

    def reload():
        assert loader.reload_all(drive, lambda: {}, repo_path=str(repo)) == {"held": None}
        return pathlib.Path(loader._extensions["held"].import_root)

    first = reload()
    peer = loader._extension_modules["held"]  # another worker's module of this version
    current = _landed(skill, repo, drive, "def register(api): pass\n")
    second = reload()
    assert second.name == staging.extension_import_identity(current) != first.name
    with monkeypatch.context() as worker:
        worker.setitem(sys.modules, peer.__name__, peer)
        assert peer._late(None) == "first"  # its late import still finds the earlier copy
    loader.unload_extension("held")
    for tree in (first, second):
        assert sorted(path.name for path in tree.iterdir()) == ["complete.json", "skill"]
    # An earlier body reads this number after a rollback; without it, that body refuses to load the skill.
    assert json.loads((second / "complete.json").read_text(encoding="utf-8"))["owner_pid"] == os.getpid()


@pytest.mark.parametrize("isolated", [False, True], ids=["in-process", "out-of-process"])
def test_a_start_sets_every_copy_it_did_not_load_aside_and_keeps_its_own(tmp_path, monkeypatch, isolated):
    """The start only renames: the maintenance child deletes. What earlier bodies left (a live number among the
    markers, both older names of a copy, markers in the copy still in use, a removed skill's copies) goes too."""
    from ouroboros.task_custody import remove_custody_trash

    monkeypatch.setattr("ouroboros.platform_layer.pid_is_alive", lambda _pid: True)
    skill, repo, drive = _prepare_extension(tmp_path, "kept", "def register(api): pass\n", [],
                                            extra_frontmatter="dependencies: [dummy_pkg]\n" if isolated else "")
    if isolated:
        _mark_isolated_deps_installed(drive, skill)
    copies, gone = (skill_state_dir(drive, name) / "__extension_imports" for name in ("kept", "gone"))
    older = [copies / f"sha256-{'0' * 64}", copies / f"sha256-{'0' * 64}-{'1' * 64}", copies / f"4242-{'a' * 32}",
             gone / f"sha256-{'0' * 64}"]
    for tree in older:
        (tree / "skill").mkdir(parents=True)
        (tree / "owners").mkdir()
        (tree / "owners" / "4242").touch()
        (tree / "complete.json").write_text('{"owner_pid": 4242}', encoding="utf-8")
    assert loader.reload_all(drive, lambda: {}, repo_path=str(repo)) == {"kept": None}
    current = copies / staging.extension_import_identity(skill)
    (current / "owners").mkdir()
    (current / "owners" / "4242").touch()
    before = current.stat().st_ino
    with monkeypatch.context() as start:
        start.setattr(staging.shutil, "rmtree", lambda *a, **kw: pytest.fail("the start deleted a copy itself"))
        staging.retire_extension_import_trees(drive)
    assert list(copies.iterdir()) == [current] and current.stat().st_ino == before and not list(gone.iterdir())
    assert sorted(path.name for path in current.iterdir()) == ["complete.json", "skill"]
    assert remove_custody_trash(drive) == {"removed": len(older) + 1, "stuck": {}, "holds": []}
    staging.retire_extension_import_trees(drive)  # the next start finds nothing to do
    assert not list((drive / "state" / "custody_trash").iterdir()) and current.is_dir()
    respelled = copies.parent.rename(copies.parent.with_name("KEPT"))  # as a Mac keeps a folder's first spelling
    staging.retire_extension_import_trees(drive)
    assert (respelled / "__extension_imports" / current.name / "skill").is_dir()


def test_a_copy_that_cannot_move_waits_for_the_next_start_and_holds_no_other(tmp_path, monkeypatch):
    """A folder in use on Windows refuses its rename: the start goes on, and that copy stays whole."""
    _skill, _repo, drive = _prepare_extension(tmp_path, "stuck", "def register(api): pass\n", [])
    copies = skill_state_dir(drive, "stuck") / "__extension_imports"
    busy, free = copies / f"sha256-{'0' * 64}", copies / f"sha256-{'1' * 64}"
    for tree in (busy, free):
        (tree / "skill").mkdir(parents=True)
    replace = pathlib.Path.replace

    def refusing(self, target):
        if self == busy:
            raise PermissionError(13, "in use")
        return replace(self, target)

    with monkeypatch.context() as windows:
        windows.setattr(pathlib.Path, "replace", refusing)
        staging.retire_extension_import_trees(drive)
    assert (busy / "skill").is_dir() and not free.exists()
    staging.retire_extension_import_trees(drive)
    assert not busy.exists()


def test_catalog_reload_counts_and_declared_input_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")  # only a worker takes the record; declared inputs narrow its key
    plugin = (
        "import os\n"
        "def register(api):\n"
        "    label = api.get_settings(['LABEL']).get('LABEL', 'unset')\n"
        "    api.register_tool('ping', lambda ctx: 'ok', description=label + os.environ.get('LANG', ''), schema={})\n"
    )
    # Each label is an ordinary setting the skill reads without a grant (a custom key would be a custom secret).
    label_keys = {"first": "OUROBOROS_UPDATE_CHANNEL", "second": "OUROBOROS_UI_LANGUAGE"}
    for name in ("first", "second"):
        skill, repo, drive = _prepare_extension(
            tmp_path, name, plugin.replace("LABEL", label_keys[name]),
            ["tool", "read_settings"], env_from_settings=[label_keys[name]],
            extra_frontmatter=f"dependencies: [dummy_pkg]\ncatalog_inputs:\n  settings: [{label_keys[name]}]\n  environment: [LANG]\n",
        )
        _mark_isolated_deps_installed(drive, skill)
    children = _catalog_children(monkeypatch)
    settings = {label_keys["first"]: "one", label_keys["second"]: "one"}

    def reload():
        assert loader.reload_all(drive, lambda: settings, repo_path=str(repo)) == {"first": None, "second": None}

    reload()
    assert children == ["first", "second"]
    trees = set((drive / "state" / "skills").glob("*/__extension_imports/sha256-*"))
    assert len(trees) == 2
    children.clear()
    for name in ("first", "second"):
        loader.unload_extension(name)
    with monkeypatch.context() as mp:
        mp.setattr(staging.shutil, "copytree", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("copy")))
        mp.setattr(staging.shutil, "rmtree", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("remove")))
        reload()
    assert children == []
    assert set((drive / "state" / "skills").glob("*/__extension_imports/sha256-*")) == trees

    # Change just one payload, keeping version constant; only its child runs.
    source = repo / "first" / "plugin.py"
    source.write_text(plugin.replace("LABEL", label_keys["first"]) + "# revised payload\n", encoding="utf-8")
    skill = find_skill(drive, "first", repo_path=str(repo))
    save_review_state(drive, "first", SkillReviewState(status="pass", content_hash=skill.content_hash))
    reload()
    assert children == ["first"]
    children.clear()
    settings[label_keys["first"]] = "two"
    reload()
    assert children == ["first"]
    for name, label in (("first", "two"), ("second", "one")):
        assert loader.get_tool(loader.extension_surface_name(name, "ping"))["description"].startswith(label)
    children.clear()
    monkeypatch.setenv("LANG", "changed-language")
    reload()
    assert children == ["first", "second"]
    children.clear()
    fingerprint = repo / "first" / ".ouroboros_env" / "fingerprint.json"
    deps = json.loads(fingerprint.read_text(encoding="utf-8"))
    fingerprint.write_text(json.dumps({**deps, "installed_at": "new-install"}), encoding="utf-8")
    reload()
    assert children == ["first"]


def _birth(drive, repo, settings, name):
    """One worker birth's reload of ``name``: a fresh process's registries and memories, its own measured window
    (``worker_main``); the fixture's files count as settled (``_RACY_NS`` is zeroed by the caller)."""
    from ouroboros import context_timing, skill_discovery_reuse as reuse, skill_identity

    loader.unload_extension(name)
    for memo in (reuse._INVENTORIES, reuse._SKILLS, reuse._DIGESTS, skill_identity._DIGESTS):
        memo.clear()
    with context_timing.measured_sections():
        results = loader.reload_all(drive, lambda: settings, repo_path=str(repo))
        return results[name], context_timing.section_spans()["work"]


@pytest.fixture
def settled(monkeypatch):
    from ouroboros import skill_discovery_reuse as reuse, skill_identity

    monkeypatch.setattr(reuse, "_RACY_NS", 0)
    monkeypatch.setattr(skill_identity, "_RACY_NS", 0)
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")  # ``_birth`` is a worker's


def _on_the_server(monkeypatch, drive, repo, settings, name):
    """One load of ``name`` in the server's role (boot, reconcile, enable, reload): not a worker's process."""
    with monkeypatch.context() as server:
        server.delenv("OUROBOROS_IN_WORKER")
        return _birth(drive, repo, settings, name)


def _catalog_children(monkeypatch) -> list:
    """Count launches without replacing Popen: containment needs its identity to retire each child."""
    from ouroboros import extension_process_runner as runner

    children, launch = [], runner.contained_popen

    def counted(popen_cls, cmd, *args, **kwargs):
        if "ouroboros.extension_process_runner" in cmd:
            children.append(json.loads(pathlib.Path(cmd[-1]).read_text(encoding="utf-8"))["skill_name"])
        return launch(popen_cls, cmd, *args, **kwargs)

    monkeypatch.setattr(runner, "contained_popen", counted)
    return children


@pytest.mark.parametrize("change_keys", ["platform", "absent"])
def test_undeclared_catalog_is_one_dry_run_per_source_identity(tmp_path, monkeypatch, settled, change_keys):
    """K5 law: with unchanged inputs a second worker runs zero catalog children and publishes the same surfaces,
    hashing each payload once where its change key is trusted (``skill_discovery_reuse.keeps``); where none is
    (Windows, a filesystem the store does not call local; forced here on every platform) the load hashes the payload
    again, that platform's repeat. A value the skill's PluginAPI cannot read is not an input, one it reads is."""
    from ouroboros import skill_discovery_reuse as reuse, skill_identity

    if change_keys == "absent":
        monkeypatch.setattr(skill_identity, "os", types.SimpleNamespace(name="nt"))  # the one name ``_change_key`` reads
    plugin = (
        "def register(api):\n"
        "    label = api.get_settings(['OUROBOROS_UI_LANGUAGE']).get('OUROBOROS_UI_LANGUAGE', 'unset')\n"
        "    api.register_tool('ping', lambda ctx: 'ok', description=label, schema={})\n"
    )
    skill, repo, drive = _prepare_extension(tmp_path, "dynamic", plugin, ["tool", "read_settings"],
                                            env_from_settings=["OUROBOROS_UI_LANGUAGE"],
                                            extra_frontmatter="dependencies: [dummy_pkg]\n")
    _mark_isolated_deps_installed(drive, skill)
    children = _catalog_children(monkeypatch)
    settings = {"OUROBOROS_UI_LANGUAGE": "one", "OUROBOROS_UPDATE_CHANNEL": "one"}

    def described():
        return loader.get_tool(loader.extension_surface_name("dynamic", "ping"))["description"]

    keeps = reuse.keeps(skill.skill_dir)  # the rule ``reused_digest`` itself follows
    assert change_keys == "platform" or not keeps

    def hashes(forms: int) -> dict:  # each digest form once; the load takes discovery's, or hashes it again unkept
        return ({"skill_hash": forms, "skill_hash_reused": 1} if keeps
                else {"skill_hash": forms + 1, "skill_hash_again": 1})

    # The first birth runs the child; its Host Service token binds a second digest form of the payload.
    assert _birth(drive, repo, settings, "dynamic") == (None, {"skills": 1, **hashes(2), "catalog_child": 1})
    first = described()
    assert _birth(drive, repo, settings, "dynamic") == (None, {"skills": 1, **hashes(1), "catalog_reused": 1})
    assert (described(), children) == (first, ["dynamic"]) and first == "one"
    settings["OUROBOROS_UPDATE_CHANNEL"] = "two"  # outside its allowlist: not what its registration can read
    assert _birth(drive, repo, settings, "dynamic")[1].get("catalog_child", 0) == 0
    settings["OUROBOROS_UI_LANGUAGE"] = "two"
    assert _birth(drive, repo, settings, "dynamic")[1]["catalog_child"] == 1
    assert (described(), children) == ("two", ["dynamic", "dynamic"])


def test_a_load_on_the_server_runs_registration_anew_and_workers_take_its_result(tmp_path, monkeypatch, settled):
    """A registration may read its own state, which no key holds. A worker with an unchanged record runs no child and
    publishes what the server published; a load on the server runs the child and replaces the record, so the worker
    born after it publishes the new catalog."""
    plugin = (
        "from pathlib import Path\n"
        "def register(api):\n"
        "    path = Path(api.get_state_dir()) / 'selected.txt'\n"
        "    selected = path.read_text() if path.exists() else 'first'\n"
        "    api.register_tool(selected, lambda ctx: 'ok', description='Selected capability', schema={})\n"
    )
    skill, repo, drive = _prepare_extension(tmp_path, "stateful", plugin, ["tool"],
                                            extra_frontmatter="dependencies: [dummy_pkg]\n")
    _mark_isolated_deps_installed(drive, skill)
    children = _catalog_children(monkeypatch)

    def published():
        return [tool for tool in ("first", "second") if loader.get_tool(loader.extension_surface_name("stateful", tool))]

    assert _on_the_server(monkeypatch, drive, repo, {}, "stateful")[0] is None
    assert (published(), children) == (["first"], ["stateful"])
    assert _birth(drive, repo, {}, "stateful")[0] is None  # a worker on the unchanged record: no child, the same catalog
    assert (published(), children) == (["first"], ["stateful"])
    (skill_state_dir(drive, "stateful") / "selected.txt").write_text("second", encoding="utf-8")
    assert _birth(drive, repo, {}, "stateful")[0] is None  # nothing has run registration since the state changed
    assert (published(), children) == (["first"], ["stateful"])
    assert _on_the_server(monkeypatch, drive, repo, {}, "stateful")[0] is None
    assert (published(), children) == (["second"], ["stateful", "stateful"])  # the reload: a child and the new catalog
    assert _birth(drive, repo, {}, "stateful")[0] is None  # the worker born after it publishes that catalog
    assert (published(), children) == (["second"], ["stateful", "stateful"])


def test_a_server_load_that_fails_leaves_no_earlier_catalog_for_a_worker(tmp_path, monkeypatch, settled):
    """A dry run that fails on the server records nothing and takes the earlier result away: the next worker runs its
    own child instead of publishing what no longer loads."""
    from ouroboros import extension_process_runner as runner

    skill, repo, drive = _prepare_extension(tmp_path, "fragile", "def register(api): pass\n", [],
                                            extra_frontmatter="dependencies: [dummy_pkg]\n")
    _mark_isolated_deps_installed(drive, skill)
    record = skill_state_dir(drive, "fragile") / "extension_catalog.json"
    runs, child = [], {"fails": False}

    def run_child(payload, **_kw):
        runs.append(payload["skill_name"])
        if child["fails"]:
            raise runner.ExtensionProcessError("register() raised")
        return {"ok": True, "content_hash": skill.content_hash}

    monkeypatch.setattr(runner, "_run_child", run_child)
    assert _on_the_server(monkeypatch, drive, repo, {}, "fragile")[0] is None and record.exists() and len(runs) == 1
    assert _birth(drive, repo, {}, "fragile")[0] is None and len(runs) == 1
    with monkeypatch.context() as in_use:  # a record the platform will not delete yet does not fail the load
        unlink = pathlib.Path.unlink
        in_use.setattr(pathlib.Path, "unlink", lambda self, *a, **kw: unlink(self, *a, **kw) if self != record else (
            _ for _ in ()).throw(PermissionError("in use")))
        assert _on_the_server(monkeypatch, drive, repo, {}, "fragile")[0] is None and len(runs) == 2
    child["fails"] = True
    assert _on_the_server(monkeypatch, drive, repo, {}, "fragile")[0] is not None and not record.exists()
    assert _birth(drive, repo, {}, "fragile")[0] is not None and len(runs) == 4  # the worker's own child, not a record


def test_catalog_record_follows_its_inputs_and_never_holds_a_failure(tmp_path, monkeypatch, settled):
    """A changed payload, grant, dependency set or interpreter runs the child again; a failed dry run leaves the
    skill not ready and records nothing, so the next load runs it again; a child that loaded other bytes than the
    key's is used but not recorded."""
    from ouroboros import extension_process_runner as runner
    from ouroboros.skill_loader import save_skill_grants

    skill, repo, drive = _prepare_extension(tmp_path, "keyed", "def register(api): pass\n", [],
                                            extra_frontmatter="dependencies: [dummy_pkg]\n")
    _mark_isolated_deps_installed(drive, skill)
    record = skill_state_dir(drive, "keyed") / "extension_catalog.json"
    runs, child = [], {"fails": True, "loaded": None}

    def run_child(payload, **_kw):  # the child's protocol answer: the bytes it loaded, or its failure
        runs.append(payload["catalog_settings"])
        if child["fails"]:
            raise runner.ExtensionProcessError("register() raised")
        return {"ok": True, "content_hash": child["loaded"] or find_skill(drive, "keyed", repo_path=str(repo)).content_hash}

    monkeypatch.setattr(runner, "_run_child", run_child)

    def birth():
        return _birth(drive, repo, {}, "keyed")[0]

    assert birth() is not None and birth() is not None  # not ready, twice: the failure was never recorded
    assert (len(runs), record.exists(), loader.is_extension_live("keyed", drive, repo_path=str(repo))) == (2, False, False)
    child.update(fails=False, loaded="other bytes")
    assert birth() is None and not record.exists()
    child["loaded"] = None
    assert birth() is None and birth() is None and len(runs) == 4 and record.exists()
    save_skill_grants(drive, "keyed", [], content_hash=skill.content_hash, requested_keys=[])  # a new grant record
    assert birth() is None and len(runs) == 5
    fingerprint = skill.skill_dir / ".ouroboros_env" / "fingerprint.json"
    fingerprint.write_text(json.dumps({**json.loads(fingerprint.read_text(encoding="utf-8")), "at": "new"}),
                           encoding="utf-8")
    assert birth() is None and len(runs) == 6
    interpreter = tmp_path / "another-python"
    interpreter.write_bytes(b"#!another interpreter\n")
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", str(interpreter))
        assert birth() is None and len(runs) == 7
    assert birth() is None and len(runs) == 8
    (skill.skill_dir / "plugin.py").write_text("def register(api): return None\n", encoding="utf-8")
    changed = find_skill(drive, "keyed", repo_path=str(repo))
    save_review_state(drive, "keyed", SkillReviewState(status="pass", content_hash=changed.content_hash))
    assert birth() is None and birth() is None and len(runs) == 9
    assert runs[-1] == {}  # the catalog child reads exactly what the key names
