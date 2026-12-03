from __future__ import annotations

import ast
import json
import os
import pathlib
import subprocess
from types import SimpleNamespace

import pytest


def _stage_constitution(repo):
    (repo / "BIBLE.md").write_text("constitution\n", encoding="utf-8")
    subprocess.run(["git", "add", "BIBLE.md"], cwd=repo, check=True, capture_output=True)


def _publish_release(repo, tag):
    subprocess.run(
        ["git", "branch", "-f", "ouroboros-stable", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "tag", tag, "HEAD"], cwd=repo, check=True, capture_output=True)


def _load_quickstart_stable_selector():
    source = pathlib.Path(__file__).resolve().parents[1].joinpath(
        "notebooks", "colab_quickstart.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {
        "_BOOTSTRAP_MANAGED_TAG_NAMESPACE",
        "_BOOTSTRAP_RELEASE_TAG_RE",
    }
    body = [
        node
        for node in tree.body
        if (
            isinstance(node, (ast.Import, ast.ImportFrom))
            and any(alias.name in {"re", "subprocess"} for alias in node.names)
        )
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in wanted for target in node.targets)
        )
        or (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {"_bootstrap_capture", "_bootstrap_stable_ref"}
        )
    ]
    namespace = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), "colab-selector", "exec"), namespace)
    return namespace["_bootstrap_stable_ref"]


def test_build_colab_settings_defaults_auto_grant_and_runtime():
    from ouroboros.colab_bootstrap import build_colab_settings, masked_secret_status
    settings = build_colab_settings({"OPENROUTER_API_KEY": "or-key", "TELEGRAM_BOT_TOKEN": "tg-token", "GITHUB_TOKEN": "gh-token"}, github_repo="anton/ouroboros", total_budget=25, runtime_mode="pro", max_workers=2)
    assert settings["GITHUB_REPO"] == "anton/ouroboros"
    assert settings["OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"] == "true"
    assert settings["OUROBOROS_UPDATE_CHANNEL"] == "stable"
    assert masked_secret_status(settings)["TELEGRAM_BOT_TOKEN"] is True


def test_build_colab_settings_uses_shipped_budget_defaults():
    from ouroboros.colab_bootstrap import build_colab_settings
    from ouroboros.config import SETTINGS_DEFAULTS

    settings = build_colab_settings({"OPENROUTER_API_KEY": "or-key"})

    assert settings["TOTAL_BUDGET"] == SETTINGS_DEFAULTS["TOTAL_BUDGET"] == 200.0
    assert (
        settings["OUROBOROS_PER_TASK_COST_USD"]
        == SETTINGS_DEFAULTS["OUROBOROS_PER_TASK_COST_USD"]
        == 50.0
    )


def test_build_colab_settings_merges_existing_owner_choices():
    # A Colab re-run must preserve prior owner choices not set by the launch knobs
    # (pinned chat, tweaked model) and drop private sentinel keys.
    from ouroboros.colab_bootstrap import build_colab_settings
    existing = {
        "TELEGRAM_CHAT_ID": "12345",
        "OUROBOROS_MODEL": "custom/model",
        "OUROBOROS_UPDATE_CHANNEL": "qa",
        "_settings_file_exists": True,
    }
    out = build_colab_settings({"OPENROUTER_API_KEY": "k"}, existing=existing)
    assert out["TELEGRAM_CHAT_ID"] == "12345"
    assert out["OUROBOROS_MODEL"] == "custom/model"
    assert out["OUROBOROS_UPDATE_CHANNEL"] == "qa"
    assert "_settings_file_exists" not in out
    assert out["OPENROUTER_API_KEY"] == "k"


def test_build_colab_settings_accepts_vision_model_override():
    from ouroboros.colab_bootstrap import build_colab_settings

    out = build_colab_settings(
        {"OPENROUTER_API_KEY": "k"},
        models={"OUROBOROS_MODEL_VISION": "google/gemini-2.5-pro"},
    )
    assert out["OUROBOROS_MODEL_VISION"] == "google/gemini-2.5-pro"


# --- the three launch knobs: explicit launch value > what Drive saved > the first launch (no worker cap) ---------

KNOBS = ("TOTAL_BUDGET", "OUROBOROS_RUNTIME_MODE", "OUROBOROS_MAX_WORKERS")
FIRST_LAUNCH = (200.0, "advanced", "")  # blank cap: the machine's memory is the limit (owner decision 09.11)
SAVED_ON_DRIVE = {"TOTAL_BUDGET": 999.0, "OUROBOROS_RUNTIME_MODE": "pro", "OUROBOROS_MAX_WORKERS": 8,
                  "TELEGRAM_CHAT_ID": "12345", "OUROBOROS_MODEL": "custom/model"}


def _knobs(settings):
    return tuple(settings[key] for key in KNOBS)


def _notebook_launch(monkeypatch, *, environment, drive):
    """Run the notebook's own non-recovery launch statements through its real settings builder."""
    from ouroboros.colab_bootstrap import build_colab_settings

    [options] = [node for node in _notebook_source_body() if getattr(node, "name", None) == "_colab_launch_options"]
    launch = compile(ast.Module(body=[options], type_ignores=[]), "colab_quickstart.py", "exec")
    for name in KNOBS:
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    scope = {"os": os}
    exec(launch, scope)  # noqa: S102 -- the repo's own notebook source
    return build_colab_settings({"OPENROUTER_API_KEY": "k"}, **scope["_colab_launch_options"](),
                                existing={**drive, "OUROBOROS_UPDATE_CHANNEL": "stable"},
                                drive_document_present=bool(drive))


def _notebook_source_body():
    path = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "colab_quickstart.py"
    return ast.parse(path.read_text(encoding="utf-8")).body


def _run_notebook_launch(repo, settings_path, saved, *, legacy_helper=False, marker_at=0, personal_ff=False,
                         marker_name="ouroboros-update-tx.json"):
    """Execute checkout/setup/Popen of the actual cell, with only task-local files and fake effects."""
    import builtins
    from contextlib import contextmanager
    from copy import deepcopy

    body = _notebook_source_body()
    start = next(i for i, node in enumerate(body) if getattr(node, "name", "") == "_bootstrap_has_pending_update")
    statements = [node for node in body[start:] if not (isinstance(node, ast.Assign)
                  and any(getattr(name, "id", None) == "REPO_DIR" for name in node.targets))]
    code = compile(ast.Module(body=statements, type_ignores=[]), "colab_quickstart.py", "exec")
    events, fds = [], []
    selected_checkout = "A"
    tip = "a" * 40
    competing_tip = "b" * 40  # an independent fetch changed FETCH_HEAD before the notebook read it
    stale_helper = SimpleNamespace(clone_or_update_repo=lambda repo_dir, source_url=None, branch="ouroboros": None)
    old_git = object()
    unrelated = object()
    cached = {"ouroboros.colab_bootstrap": stale_helper, "supervisor.git_ops": old_git, "colab_test_peer": unrelated}
    initial_cache = dict(cached)

    def take_lock(fd, mode):
        assert mode == 6
        events.append("lock")
        fds.append(fd)
        if events.count("lock") == marker_at:
            (repo / ".git" / marker_name).write_text("{}", encoding="utf-8")

    def writer(name, result=None):
        os.fstat(fds[-1])  # verify the real fixture file is still held open at the writer
        events.append(name)
        return result

    def read_lazy_dependency():
        # The current helper's configure/clone implementations import Git on call.
        # If the cell restored the old cache immediately after `from ... import`, that
        # dependency is stale even though the helper itself has the new ABI.
        selected = cached.setdefault("supervisor.git_ops", fresh_git)
        assert selected is fresh_git

    fresh_git = object()

    def app_writer(name, result=None):
        read_lazy_dependency()
        return writer(name, result)

    def run(args, **_kwargs):
        if args[1:4] == ["-m", "pip", "install"]:
            events.append("pip")
        else:
            assert args == ["git", "merge", "--ff-only", tip]
            writer("bridge_merge")

    def start_server(args, *, cwd, env):
        assert cwd == str(repo)
        expected = ["server"] if legacy_helper else ["server", selected_checkout]
        events.append("Popen")
        if args[:2] == ["python", "-c"]:
            def export(r, d, s):
                assert (r, d, s) == (repo, settings_path.parent, settings_path)
                events.append("child_export")

            def imported(name, *a, **kw):
                if name == "ouroboros.colab_bootstrap":
                    events.append("child_import")  # an adoption hook here belongs to the server's process
                    return SimpleNamespace(export_colab_env=export, server_command=lambda _: expected)
                if name == "sys":
                    return SimpleNamespace(argv=["-c", *args[3:]], path=[])
                if name == "os":
                    return SimpleNamespace(execv=lambda program, argv: execs.append((program, argv)))
                return builtins.__import__(name, *a, **kw)

            execs = []
            exec(args[2], {"__builtins__": {**vars(builtins), "__import__": imported}})  # inert child launch ABI
            assert execs == [(expected[0], expected)]
        else:
            assert args == expected
        return SimpleNamespace(pid=123)

    def configure_origin(_repo, _data_dir, settings):
        nonlocal selected_checkout
        assert _repo == repo and settings["builder"] == "A"
        assert settings["GITHUB_REPO"] == saved.get("GITHUB_REPO", "")
        app_writer("origin")
        settings["GITHUB_REPO"] = "owner/resolved"
        if personal_ff:
            selected_checkout = "B"
        return {"ok": True, "repo": "owner/resolved", "restored_from_origin": personal_ff}

    def save_settings(_data_dir, settings, selected):
        assert _data_dir == settings_path.parent
        app_writer("settings")
        settings_path.write_text(json.dumps({**settings, "writer": selected}), encoding="utf-8")
        return settings_path

    def import_cell(name, *args, **kwargs):
        if name == "fcntl":
            return SimpleNamespace(flock=take_lock, LOCK_EX=2, LOCK_NB=4)
        if name == "ouroboros.colab_bootstrap":
            assert not (repo / ".git" / "ouroboros-body-adoption").exists(), "adoption entry reached in notebook kernel"
            os.fstat(fds[-1])  # even a fresh, read-only package import is protected from a concurrent arm
            if name in cached:
                return cached[name]
            assert "supervisor.git_ops" not in cached and cached["colab_test_peer"] is unrelated
            selected = selected_checkout
            helper = dict(export_colab_env=lambda *_: events.append("export_env"),
                          server_command=lambda _: ["server"] if legacy_helper else ["server", selected])
            if not legacy_helper:  # The pinned historical checkout exported only these two of the names the cell needs.
                def build(secrets, *, existing, drive_document_present, github_repo="", **launch):
                    assert drive_document_present is bool(saved) and secrets == {"TELEGRAM_BOT_TOKEN": "fixture"}
                    document = {"builder": selected, "GITHUB_REPO": github_repo or existing.get("GITHUB_REPO", ""),
                                "launch": launch, "channel": existing["OUROBOROS_UPDATE_CHANNEL"]}
                    if selected == "B":
                        document["new_format"] = existing["new_format"]  # A does not recognize this saved field
                    elif not github_repo and "new_format" in existing:
                        existing["new_format"].clear()  # a provisional normalization can mutate nested fields
                    return document

                helper.update(clone_or_update_repo=lambda *_a, **_kw: app_writer("managed_ff"),
                    build_colab_settings=build,
                    collect_colab_secrets=lambda: events.append("secrets") or {"TELEGRAM_BOT_TOKEN": "fixture"},
                    configure_colab_personal_origin=configure_origin,
                    write_colab_settings=lambda d, s: save_settings(d, s, selected), masked_secret_status=lambda _: {},
                    ensure_native_telegram_live=lambda **_: events.append("telegram") or {})
            cached[name] = SimpleNamespace(**helper)
            return cached[name]
        if name == "ouroboros.update_channels":
            assert not legacy_helper, "the historical checkout does not contain update_channels"
            events.append("channel_import")
            return SimpleNamespace(get_update_branch=lambda _: "ouroboros", normalize_update_channel=lambda ch: ch)
        return builtins.__import__(name, *args, **kwargs)

    def fetch_bridge(args, *, cwd):
        assert cwd == repo and args == ["fetch", "--no-tags", "--no-write-fetch-head",
            "https://github.com/razzant/ouroboros.git", "+refs/heads/ouroboros:refs/ouroboros-colab/pre-channel"]
        writer("bridge_fetch")

    def resolve_bridge(_repo, args):
        assert _repo == repo and args[:2] == ["rev-parse", "--verify"]
        return 0, {"refs/ouroboros-colab/pre-channel^{commit}": tip, "FETCH_HEAD^{commit}": competing_tip}[args[-1]], ""

    scope = dict(REPO_DIR=repo, DATA_DIR=settings_path.parent, pathlib=pathlib, json=json, contextmanager=contextmanager,
                 deepcopy=deepcopy,
                 importlib=SimpleNamespace(invalidate_caches=lambda: None),
                 os=SimpleNamespace(path=os.path, chdir=lambda _: None, environ={"OUROBOROS_MAX_WORKERS": "4"}),
                 sys=SimpleNamespace(path=[], executable="python", modules=cached),
                 subprocess=SimpleNamespace(run=run, Popen=start_server),
                 _bootstrap_git=fetch_bridge, _bootstrap_capture=resolve_bridge,
                 _bootstrap_ref_has_constitution=lambda _repo, ref: ref == tip, _bootstrap_channel="development",
                 _settings_file=settings_path, _existing_settings=saved,
                 __builtins__={**vars(builtins), "__import__": import_cell})
    exec(code, scope)  # noqa: S102 -- the repo's own notebook source
    assert cached == initial_cache and cached["ouroboros.colab_bootstrap"] is stale_helper
    assert scope["server"].pid == 123  # the caller still owns the notebook's server handle
    return events, scope


def _run_notebook_repo_recovery(repo, settings_path, saved):
    events, scope = _run_notebook_launch(repo, settings_path, saved, legacy_helper=True)
    assert scope["_resume_pending_update"] is True
    assert scope["settings"] is saved and scope["settings_path"] == settings_path
    assert events == ["lock", "pip", "Popen", "child_import", "child_export"]


@pytest.mark.parametrize("marker_at", [0, 1, 2, 3])
def test_quickstart_pins_legacy_bridge_and_checks_intent_at_either_writer(tmp_path, marker_at):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)  # pre-channel checkout: no update_channels.py on disk
    saved = {"existing": True}
    events, scope = _run_notebook_launch(repo, tmp_path / "settings.json", saved, marker_at=marker_at)
    if marker_at == 1:  # Apply's record became visible before the first lock acquisition
        assert events == ["lock", "pip", "Popen", "child_import", "child_export"]
    else:
        assert events[:7] == ["lock", "bridge_fetch", "bridge_merge", "channel_import", "managed_ff", "pip", "lock"]
        after_input = ["secrets", "lock"] if marker_at != 2 else []
        assert events[7:] == after_input + (["Popen", "child_import", "child_export"] if marker_at else
                                          ["origin", "settings", "export_env", "Popen", "telegram"])
    assert scope["_resume_pending_update"] is bool(marker_at)
    assert (scope["settings"] is saved) is bool(marker_at)


@pytest.mark.parametrize("marker_at", [1, 2, 3])
def test_armed_checkout_starts_in_the_server_child_not_the_notebook(tmp_path, marker_at):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    path = tmp_path / "settings.json"
    path.write_bytes(b'{"existing": true}')
    events, scope = _run_notebook_launch(repo, path, json.loads(path.read_bytes()), marker_at=marker_at,
                                         marker_name="ouroboros-body-adoption", legacy_helper=marker_at == 1)
    assert scope["_resume_pending_update"] and path.read_bytes() == b'{"existing": true}'
    assert events[-3:] == ["Popen", "child_import", "child_export"] and events.count("Popen") == 1
    assert "settings" not in events and "origin" not in events and "telegram" not in events


@pytest.mark.parametrize("personal_ff", [False, True])
def test_quickstart_writes_settings_with_the_final_personal_checkout(tmp_path, personal_ff):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    path = tmp_path / "settings.json"
    saved = {"GITHUB_REPO": "owner/saved", "new_format": {"value": 0}}
    path.write_text(json.dumps(saved), encoding="utf-8")
    events, _scope = _run_notebook_launch(repo, path, saved, personal_ff=personal_ff)
    selected = "B" if personal_ff else "A"
    expected = {"builder": selected, "writer": selected, "GITHUB_REPO": "owner/resolved",
                "launch": {"max_workers": 4}, "channel": "development"}
    if personal_ff:
        expected["new_format"] = {"value": 0}
    assert saved["new_format"] == {"value": 0}
    assert json.loads(path.read_bytes()) == expected
    assert events.count("secrets") == events.count("origin") == events.count("settings") == 1
    assert events[-5:] == ["origin", "settings", "export_env", "Popen", "telegram"]


@pytest.mark.parametrize(("environment", "expected"), [
    ({}, (999.0, "pro", 8)),  # nothing explicit: every saved choice survives
    # An explicit value equal to the first-launch default is still a choice, and beats what Drive saved.
    ({"TOTAL_BUDGET": "200", "OUROBOROS_RUNTIME_MODE": "advanced", "OUROBOROS_MAX_WORKERS": "1"},
     (200.0, "advanced", 1)),
    ({"TOTAL_BUDGET": "200"}, (200.0, "pro", 8)),
])
def test_notebook_launch_keeps_saved_knobs_unless_one_is_explicit(monkeypatch, environment, expected):
    out = _notebook_launch(monkeypatch, environment=environment, drive=SAVED_ON_DRIVE)
    assert _knobs(out) == expected
    # Everything else the Drive document holds survives, and the launch's own host rule is untouched.
    assert out["TELEGRAM_CHAT_ID"] == "12345" and out["OUROBOROS_MODEL"] == "custom/model"
    assert out["OUROBOROS_SERVER_HOST"] == "127.0.0.1"


@pytest.mark.parametrize(("environment", "drive", "expected"), [
    ({"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": "3"}, {}, 3),  # an explicit launch number, on an empty Drive
    ({"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": "3"}, {"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 8}, 3),
    ({}, {"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 8}, 8),  # not explicit: what Drive saved stays
    ({}, {}, ""),  # neither: the shipped no number
    # Spelled as the settings document reads it: blank or an unlimited word is no number, a typo the finite 6.
    ({"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": ""}, {"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 8}, ""),
    ({"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": "unlimited"}, {"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 8}, ""),
    ({"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": "\u221e"}, {"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 8}, ""),
    ({"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": "six"}, {"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 8}, 6),
])
def test_notebook_launch_passes_an_explicit_per_root_subagent_number_like_the_worker_cap(
        monkeypatch, environment, drive, expected):
    monkeypatch.delenv("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", raising=False)
    out = _notebook_launch(monkeypatch, environment=environment, drive=drive)
    assert out["OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"] == expected


@pytest.mark.parametrize(("drive", "expected"), [
    ({}, FIRST_LAUNCH),  # a first launch: no Drive document at all
    ({"TOTAL_BUDGET": 999.0}, (999.0, "advanced", "")),  # a document holding one keeps it, the rest are first-launch
    ({"OUROBOROS_MAX_WORKERS": 8}, (200.0, "advanced", 8)),
])
def test_notebook_first_launch_takes_the_triple_only_for_what_drive_does_not_hold(monkeypatch, drive, expected):
    assert _knobs(_notebook_launch(monkeypatch, environment={}, drive=drive)) == expected


@pytest.mark.parametrize(("saved", "marked", "expected"), [
    (1, False, ""),  # Colab's own first-launch 1 from before the optional cap: read once as blank
    (10, False, ""),  # the settings form's 10, saved on every save before: blank
    ("10", False, ""),
    (40, False, 40),  # any other number stays the owner's cap
    (1, True, 1),  # a marked document's 1 is the owner's choice: never read as blank again
    (10, True, 10),
])
def test_a_drive_document_from_before_the_optional_cap_reads_its_defaults_as_blank_once(saved, marked, expected):
    """Owner decision 09.11, migration A: Colab's first-launch 1 and the form's 10 meant no choice; the launch reads them
    as blank and writes the format marker, so a later 1 or 10 the owner sets stays theirs. Other values stay."""
    from ouroboros.colab_bootstrap import build_colab_settings
    from ouroboros.settings_scales import OWNER_CAP_FORMAT_KEY, SUBAGENT_CAP_FORMAT_KEY

    per_root = "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"  # its shipped 6 likewise; a marked 6 is the owner's
    drive = {"OUROBOROS_MAX_WORKERS": saved, per_root: 6,
             **({OWNER_CAP_FORMAT_KEY: 1, SUBAGENT_CAP_FORMAT_KEY: 1} if marked else {})}
    out = build_colab_settings({}, existing=drive)
    assert out["OUROBOROS_MAX_WORKERS"] == expected and out[OWNER_CAP_FORMAT_KEY] == 1
    assert out[per_root] == (6 if marked else "") and out[SUBAGENT_CAP_FORMAT_KEY] == 1
    assert build_colab_settings({}, existing=out)["OUROBOROS_MAX_WORKERS"] == expected, "it never repeats"
    assert build_colab_settings({}, existing=out)[per_root] == (6 if marked else "")


def test_a_repeat_launch_through_drive_keeps_the_saved_triple_and_an_app_edit_between_launches(monkeypatch, tmp_path):
    """The Drive document the first launch wrote is what the second reads; a choice made in the app between
    the two launches (Drive changes, the kernel's environment does not) is the one that survives the repeat."""
    from unittest import mock

    from ouroboros.colab_bootstrap import export_colab_env, write_colab_settings

    data = tmp_path / "data"
    with mock.patch.dict(os.environ):  # export_colab_env updates the process environment
        first = _notebook_launch(monkeypatch, environment={}, drive=SAVED_ON_DRIVE)
        path = write_colab_settings(data, first)
        exported = export_colab_env(tmp_path / "repo", data, path)
        assert not set(exported) & set(KNOBS), "the exporter never turns a built knob into a launch variable"
        assert not set(KNOBS) & set(os.environ), "so the kernel's environment still holds no knob"
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert _knobs(saved) == (999.0, "pro", 8)
        repeat = _notebook_launch(monkeypatch, environment={}, drive=saved)
        assert _knobs(repeat) == (999.0, "pro", 8)
        # The owner changes all three in the app; the next launch of the same kernel keeps THEIR values.
        edited = {**saved, "TOTAL_BUDGET": 123.0, "OUROBOROS_RUNTIME_MODE": "light", "OUROBOROS_MAX_WORKERS": 6}
        assert _knobs(_notebook_launch(monkeypatch, environment={}, drive=edited)) == (123.0, "light", 6)


@pytest.mark.parametrize(("environment", "error"), [
    ({"TOTAL_BUDGET": ""}, ValueError), ({"TOTAL_BUDGET": "lots"}, ValueError),
    ({"OUROBOROS_MAX_WORKERS": "many"}, ValueError),
])
def test_a_set_but_blank_or_malformed_launch_variable_still_fails_as_it_did(monkeypatch, environment, error):
    """Unset is "not given"; a set variable is a choice and goes through the same ``float``/``int`` as before."""
    with pytest.raises(error):
        _notebook_launch(monkeypatch, environment=environment, drive=SAVED_ON_DRIVE)


def test_an_explicit_runtime_mode_is_stored_as_given_and_read_through_the_existing_normalization(monkeypatch):
    from ouroboros.config import normalize_settings_raw

    out = _notebook_launch(monkeypatch, environment={"OUROBOROS_RUNTIME_MODE": "bogus"}, drive=SAVED_ON_DRIVE)
    assert out["OUROBOROS_RUNTIME_MODE"] == "bogus", "never silently replaced by the saved 'pro', never treated as unset"
    assert normalize_settings_raw(dict(out))["OUROBOROS_RUNTIME_MODE"] == "advanced", "the reader's closed enum decides"


def test_build_colab_settings_direct_callers_follow_the_same_precedence():
    from ouroboros.colab_bootstrap import build_colab_settings

    assert _knobs(build_colab_settings({}, existing=SAVED_ON_DRIVE)) == (999.0, "pro", 8)
    assert _knobs(build_colab_settings({})) == FIRST_LAUNCH
    assert _knobs(build_colab_settings({}, existing=SAVED_ON_DRIVE, total_budget=25, runtime_mode="cyber_pro", max_workers=3)) == (25.0, "cyber_pro", 3)
    # An explicit zero-like value is still explicit (not "unset").
    assert build_colab_settings({}, existing=SAVED_ON_DRIVE, total_budget=0.0)["TOTAL_BUDGET"] == 0.0
    # Credentials keep their rule: a blank collected secret never wipes the saved one.
    out = build_colab_settings({"OPENROUTER_API_KEY": ""}, existing={**SAVED_ON_DRIVE, "OPENROUTER_API_KEY": "saved-key"})
    assert out["OPENROUTER_API_KEY"] == "saved-key"


def test_build_colab_settings_normalizes_explicit_update_channel():
    from ouroboros.colab_bootstrap import build_colab_settings

    development = build_colab_settings(
        {"OPENROUTER_API_KEY": "k"},
        existing={"OUROBOROS_UPDATE_CHANNEL": " DEVELOPMENT "},
    )
    invalid = build_colab_settings(
        {"OPENROUTER_API_KEY": "k"},
        existing={"OUROBOROS_UPDATE_CHANNEL": "unknown"},
    )
    assert development["OUROBOROS_UPDATE_CHANNEL"] == "development"
    assert invalid["OUROBOROS_UPDATE_CHANNEL"] == "stable"

def test_quickstart_waits_on_the_server_only_while_its_process_lives():
    """The boot wait has no clock: the notebook hands it the server process's liveness, so a server
    that exits before it answers ends the wait with that exit instead of retrying forever."""
    import ast

    source = pathlib.Path(__file__).resolve().parents[1].joinpath("notebooks", "colab_quickstart.py").read_text(encoding="utf-8")
    [call] = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
              and getattr(node.func, "id", "") == "ensure_native_telegram_live"]
    alive = {keyword.arg: keyword.value for keyword in call.keywords}["alive"]
    scope = {}
    predicate = eval(compile(ast.Expression(alive), "colab_quickstart.py", "eval"), scope)  # noqa: S307 -- the repo's own source
    for returncode, lives in ((None, True), (0, False), (1, False)):
        scope["server"] = type("Process", (), {"poll": staticmethod(lambda code=returncode: code)})
        assert predicate() is lives, (returncode, lives)


def test_quickstart_uses_clone_or_update_repo_helper():
    source = pathlib.Path(__file__).resolve().parents[1].joinpath("notebooks", "colab_quickstart.py").read_text(encoding="utf-8")
    assert "clone_or_update_repo" in source
    assert '"stable": "main"' in source
    assert '"qa": "ouroboros-stable"' in source
    assert '"development": "ouroboros"' in source
    bootstrap_pos = source.index("_bootstrap_channel = str(")
    initial_clone_pos = source.index('"clone", "--no-checkout"')
    stable_resolve_pos = source.index("_initial_source_ref = _bootstrap_stable_ref(REPO_DIR)")
    initial_check_pos = source.index("if not _bootstrap_ref_has_constitution(REPO_DIR, _initial_source_ref)")
    detached_pos = source.index('"checkout", "--detach", _initial_source_ref')
    legacy_check_pos = source.index("if rc or not target or not _bootstrap_ref_has_constitution(REPO_DIR, target)")
    legacy_merge_pos = source.index('["git", "merge", "--ff-only", target]')
    import_pos = source.index("from ouroboros.colab_bootstrap import")
    channel_pos = source.index("_requested_channel = normalize_update_channel")
    clone_pos = source.index("clone_or_update_repo(REPO_DIR", channel_pos)
    pip_pos = source.index('"pip", "install"', clone_pos)
    assert bootstrap_pos < initial_clone_pos < stable_resolve_pos < initial_check_pos < detached_pos < import_pos
    assert legacy_check_pos < legacy_merge_pos < import_pos < channel_pos < clone_pos < pip_pos
    assert "source_branch=_source_branch" in source
    assert 'local_branch="ouroboros"' in source
    assert 'not (REPO_DIR / "ouroboros" / "update_channels.py").is_file()' in source
    assert "if not isinstance(_existing_settings, dict):" in source


def test_quickstart_stable_selector_ignores_untagged_main_tip(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "BIBLE.md").write_text("constitution\n", encoding="utf-8")
    subprocess.run(["git", "add", "BIBLE.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "release"], cwd=repo, check=True)
    release_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/ouroboros-stable", release_sha],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        ["git", "update-ref", "refs/ouroboros-managed/tags/v1.2.3", release_sha],
        cwd=repo,
        check=True,
    )
    (repo / "unreleased.txt").write_text("main tip\n", encoding="utf-8")
    subprocess.run(["git", "add", "unreleased.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "unreleased main"], cwd=repo, check=True)
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=repo, check=True
    )

    selected = _load_quickstart_stable_selector()(repo)

    assert selected == "refs/ouroboros-managed/tags/v1.2.3"
    selected_sha = subprocess.run(
        ["git", "rev-parse", f"{selected}^{{commit}}"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert selected_sha == release_sha


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("100644 blob deadbeef 12\tBIBLE.md\n", True),
        ("100644 blob deadbeef 0\tBIBLE.md\n", False),
        ("120000 blob deadbeef 12\tBIBLE.md\n", False),
        ("", False),
    ],
)
def test_official_ref_constitution_predicate(monkeypatch, tmp_path, entry, expected):
    import supervisor.update_source as update_source

    monkeypatch.setattr(
        update_source.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout=entry),
    )

    assert update_source.official_ref_has_constitution(
        "managed/main", repo_dir=tmp_path
    ) is expected


def test_clone_or_update_repo_rejects_target_without_constitution_before_checkout(tmp_path):
    from ouroboros.colab_bootstrap import clone_or_update_repo

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=upstream, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=upstream, check=True)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=upstream, check=True, capture_output=True)
    (upstream / "marker.txt").write_text("unsafe\n", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=upstream, check=True)
    subprocess.run(["git", "commit", "-m", "missing constitution"], cwd=upstream, check=True, capture_output=True)
    _publish_release(upstream, "v0.0.1")

    checkout = tmp_path / "checkout"
    with pytest.raises(RuntimeError, match="lacks a non-empty regular BIBLE.md"):
        clone_or_update_repo(checkout, source_url=str(upstream))

    assert not (checkout / "marker.txt").exists()


def test_colab_network_timeout_kills_process_tree(monkeypatch):
    import ouroboros.colab_bootstrap as bootstrap
    import ouroboros.platform_layer as platform_layer

    killed = []

    class HungProcess:
        returncode = 1

        def __init__(self):
            self.calls = 0

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(["git", "clone"], timeout)
            return "", ""

    proc = HungProcess()
    monkeypatch.setattr(bootstrap.subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(bootstrap, "get_managed_update_fetch_timeout_sec", lambda: 0.01)
    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda value: killed.append(value))

    with pytest.raises(RuntimeError, match="timed out"):
        bootstrap._run_colab_git_network(["clone", "upstream", "checkout"])

    assert killed == [proc]


def test_personal_origin_restore_uses_its_bounded_fetch_not_the_latest_check(tmp_path, monkeypatch):
    import ouroboros.colab_bootstrap as bootstrap

    calls = []
    monkeypatch.setattr(
        bootstrap,
        "_run_colab_git_network",
        lambda args, cwd=None: calls.append((args, cwd)),
    )

    tip = "a" * 40
    ref = "refs/ouroboros-colab/personal/ouroboros"

    def run(args, **_kwargs):
        calls.append(args)
        # Check for Updates has overwritten the shared fetch record with a different valid SHA.
        sha = {f"{ref}^{{commit}}": tip, "FETCH_HEAD^{commit}": "b" * 40}.get(args[-1], "")
        return subprocess.CompletedProcess(args, 0, sha + "\n", "")

    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    assert bootstrap._ff_to_origin_if_ahead(tmp_path, "ouroboros") is True
    assert calls == [(["fetch", "--no-write-fetch-head", "--refmap=", "origin",
                       f"+refs/heads/ouroboros:{ref}"], tmp_path),
                     ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], ["git", "merge", "--ff-only", tip]]


def test_clone_or_update_repo_fast_forwards_existing_checkout(tmp_path, monkeypatch):
    from importlib import util
    import sys

    import supervisor
    from ouroboros.colab_bootstrap import clone_or_update_repo, configure_colab_personal_origin
    from supervisor import git_ops as original_git_ops, update_source

    upstream = tmp_path / "upstream"; upstream.mkdir()
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=upstream, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=upstream, check=True)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=upstream, check=True, capture_output=True)
    _stage_constitution(upstream)
    (upstream / "marker.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v1"], cwd=upstream, check=True, capture_output=True)
    _publish_release(upstream, "v1.0.0")
    checkout = tmp_path / "checkout"
    clone_or_update_repo(
        checkout,
        source_url=str(upstream),
        source_branch="main",
        local_branch="ouroboros",
    )
    fallback_sha = subprocess.run(
        ["git", "rev-parse", "ouroboros-stable"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (upstream / "marker.txt").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v2"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(
        ["git", "branch", "-f", "ouroboros-stable", "HEAD"],
        cwd=upstream,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "tag", "v1.0.1", "HEAD"], cwd=upstream, check=True, capture_output=True)
    # A notebook can keep the old channel resolver loaded across its fast-forward.
    # Load the new facade with only the exported names already used by the old helper.
    cached = SimpleNamespace(**{name: getattr(update_source, name) for name in (
        "FETCH_TIMEOUT_RC", "MANAGED_TAG_NAMESPACE", "_git_network_bounded", "_managed_update_target",
        "git_fetch_bounded", "official_ref_has_constitution", "resolve_managed_update_target",
    )})
    monkeypatch.setitem(sys.modules, "supervisor.update_source", cached)
    monkeypatch.setattr(supervisor, "update_source", cached)
    spec = util.spec_from_file_location("supervisor.git_ops", original_git_ops.__file__)
    git_ops = util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "supervisor.git_ops", git_ops)
    monkeypatch.setattr(supervisor, "git_ops", git_ops)
    spec.loader.exec_module(git_ops)
    clone_or_update_repo(
        checkout,
        source_url=str(upstream),
        source_branch="main",
        local_branch="ouroboros",
    )
    assert (checkout / "marker.txt").read_text(encoding="utf-8") == "v2\n"
    assert subprocess.run(
        ["git", "rev-parse", "ouroboros-stable"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() == fallback_sha
    assert subprocess.run(
        ["git", "rev-parse", "ouroboros"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() != fallback_sha
    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert branch == "ouroboros"
    assert subprocess.run(
        ["git", "config", "user.name"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() == "Ouroboros"
    assert subprocess.run(
        ["git", "config", "user.email"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() == "ouroboros@local.mac"
    meta = json.loads((checkout / ".git" / "ouroboros-managed.json").read_text(encoding="utf-8"))
    assert meta["source_branch"] == "main"
    assert meta["managed_local_branch"] == "ouroboros"
    assert meta["colab_source_mode"] is True
    assert meta["managed_repo_dir"] == str(checkout.resolve())
    import ouroboros.update_channels as update_channels

    git_ops.init(checkout, tmp_path / "data", "")
    monkeypatch.setattr(update_channels, "get_update_branch", lambda settings=None: "ouroboros-stable")
    assert git_ops._managed_update_target() == (
        "managed",
        "ouroboros-stable",
        "managed/ouroboros-stable",
    )
    # An old helper's genuine pathless record continues to select the feed
    # at this custom path, without being rebound on notebook rerun.
    meta.pop("managed_repo_dir")
    meta_path = checkout / ".git" / "ouroboros-managed.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    clone_or_update_repo(checkout, str(upstream))
    assert "managed_repo_dir" not in json.loads(meta_path.read_bytes())
    assert git_ops._managed_update_target()[2] == "managed/ouroboros-stable"
    # Restore a personal commit in the same kernel; only account selection is faked.
    subprocess.run(["git", "checkout", "-qb", "ouroboros"], cwd=upstream, check=True, capture_output=True)
    (upstream / "personal.txt").write_text("prior work\n", encoding="utf-8")
    subprocess.run(["git", "add", "personal.txt"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "personal"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "tag", "-a", "personal-version", "-m", "saved version"], cwd=upstream, check=True)

    def local_origin(*_args, **_kwargs):
        subprocess.run(["git", "remote", "add", "origin", str(upstream)], cwd=checkout,
                       check=True, capture_output=True)
        return True, "selected fixture origin", "fixture/personal"

    monkeypatch.setattr(git_ops, "configure_personal_remote", local_origin)
    personal = configure_colab_personal_origin(checkout, tmp_path / "data", {"GITHUB_TOKEN": "fixture"})
    assert personal["restored_from_origin"] is True
    assert (checkout / "personal.txt").read_text(encoding="utf-8") == "prior work\n"
    assert subprocess.check_output(["git", "cat-file", "-t", "refs/tags/personal-version"], cwd=checkout).strip() == b"tag"
    assert subprocess.check_output(["git", "rev-parse", "personal-version^{commit}"], cwd=checkout) == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout)


def test_clone_or_update_repo_keeps_local_branch_across_all_channels(tmp_path):
    from ouroboros.colab_bootstrap import clone_or_update_repo

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=upstream, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=upstream, check=True)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=upstream, check=True, capture_output=True)
    _stage_constitution(upstream)
    (upstream / "channel.txt").write_text("stable\n", encoding="utf-8")
    subprocess.run(["git", "add", "channel.txt"], cwd=upstream, check=True)
    subprocess.run(["git", "commit", "-m", "stable"], cwd=upstream, check=True, capture_output=True)
    _publish_release(upstream, "v1.0.0")
    for source_branch, marker in (("ouroboros-stable", "qa\n"), ("ouroboros", "development\n")):
        subprocess.run(["git", "checkout", "-B", source_branch, "main"], cwd=upstream, check=True, capture_output=True)
        (upstream / "channel.txt").write_text(marker, encoding="utf-8")
        subprocess.run(["git", "add", "channel.txt"], cwd=upstream, check=True)
        subprocess.run(["git", "commit", "-m", source_branch], cwd=upstream, check=True, capture_output=True)

    for source_branch, marker in (
        ("main", "stable\n"),
        ("ouroboros-stable", "qa\n"),
        ("ouroboros", "development\n"),
    ):
        checkout = tmp_path / f"checkout-{source_branch}"
        clone_or_update_repo(
            checkout,
            source_url=str(upstream),
            source_branch=source_branch,
            local_branch="ouroboros",
        )
        assert (checkout / "channel.txt").read_text(encoding="utf-8") == marker
        current = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=checkout,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert current == "ouroboros"
        fallback_marker = subprocess.run(
            ["git", "show", "ouroboros-stable:channel.txt"],
            cwd=checkout,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert fallback_marker == "stable\n"

    # Match the notebook's two-stage QA bootstrap: importing from a detached
    # selected channel must not consume the local stable recovery branch name.
    checkout = tmp_path / "checkout-qa-bootstrap"
    subprocess.run(
        ["git", "clone", "--no-checkout", str(upstream), str(checkout)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "checkout", "--detach", "origin/ouroboros-stable"],
        cwd=checkout,
        check=True,
        capture_output=True,
    )
    clone_or_update_repo(
        checkout,
        source_url=str(upstream),
        source_branch="ouroboros-stable",
        local_branch="ouroboros",
    )
    stable = subprocess.run(
        ["git", "rev-parse", "ouroboros-stable"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    main = subprocess.run(
        ["git", "rev-parse", "managed/main"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert stable == main


def test_clone_or_update_repo_does_not_silently_use_stale_ref_after_fetch_failure(tmp_path):
    from ouroboros.colab_bootstrap import clone_or_update_repo

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=upstream, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=upstream, check=True)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=upstream, check=True, capture_output=True)
    _stage_constitution(upstream)
    (upstream / "marker.txt").write_text("fresh\n", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=upstream, check=True)
    subprocess.run(["git", "commit", "-m", "fresh"], cwd=upstream, check=True, capture_output=True)
    _publish_release(upstream, "v1.0.0")
    checkout = tmp_path / "checkout"
    clone_or_update_repo(checkout, source_url=str(upstream))

    with pytest.raises(RuntimeError, match="official update fetch failed"):
        clone_or_update_repo(
            checkout,
            source_url=str(tmp_path / "missing-upstream"),
            source_branch="main",
        )
    assert (checkout / "marker.txt").read_text(encoding="utf-8") == "fresh\n"


def test_clone_or_update_repo_preserves_local_ahead_when_switching_channel(tmp_path):
    from ouroboros.colab_bootstrap import clone_or_update_repo

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=upstream, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=upstream, check=True)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=upstream, check=True, capture_output=True)
    _stage_constitution(upstream)
    (upstream / "channel.txt").write_text("stable\n", encoding="utf-8")
    subprocess.run(["git", "add", "channel.txt"], cwd=upstream, check=True)
    subprocess.run(["git", "commit", "-m", "stable"], cwd=upstream, check=True, capture_output=True)
    _publish_release(upstream, "v1.0.0")
    subprocess.run(["git", "checkout", "-b", "ouroboros"], cwd=upstream, check=True, capture_output=True)
    (upstream / "channel.txt").write_text("development\n", encoding="utf-8")
    subprocess.run(["git", "add", "channel.txt"], cwd=upstream, check=True)
    subprocess.run(["git", "commit", "-m", "development"], cwd=upstream, check=True, capture_output=True)

    checkout = tmp_path / "checkout"
    clone_or_update_repo(
        checkout,
        source_url=str(upstream),
        source_branch="ouroboros",
    )
    clone_or_update_repo(
        checkout,
        source_url=str(upstream),
        source_branch="main",
    )

    assert (checkout / "channel.txt").read_text(encoding="utf-8") == "development\n"
    current = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert current == "ouroboros"

def test_get_colab_secret_optional_returns_empty_without_prompt(monkeypatch):
    from ouroboros.colab_bootstrap import get_colab_secret
    monkeypatch.delenv("OUROBOROS_TEST_ABSENT_KEY", raising=False)
    # required=False must never block on getpass when the secret is absent.
    assert get_colab_secret("OUROBOROS_TEST_ABSENT_KEY", required=False) == ""

def _native_telegram_index(*, missing=None, conflict=None):
    return {
        "skills": [{
            "name": "telegram",
            "source": "native",
            "review_profile": "native_seed",
            "executable_review": True,
            "review_stale": False,
            "conflict": conflict,
            "grants": {
                "missing_keys": list(missing or []),
                "missing_permissions": [],
            },
        }]
    }


def test_ensure_native_telegram_grants_enables_and_sets_poc_modes(monkeypatch):
    from ouroboros.colab_bootstrap import ensure_native_telegram_live
    calls = []
    index_calls = 0
    monkeypatch.setattr("ouroboros.colab_bootstrap.time.sleep", lambda _seconds: None)
    def fake_request(method, path, body=None, timeout=None):
        nonlocal index_calls
        calls.append((method, path, body, timeout))
        if path == "/api/health":
            return 200, {"ok": True}
        if path == "/api/extensions":
            index_calls += 1
            payload = _native_telegram_index(missing=["TELEGRAM_BOT_TOKEN"])
            payload["skills"][0]["grants"]["missing_permissions"] = ["subscribe_event:chat.outbound"]
            if index_calls == 1:
                payload["skills"][0]["executable_review"] = False
                payload["skills"][0]["review_stale"] = True
            return 200, payload
        if path.endswith("/grants"):
            assert index_calls == 2
        return 200, {"ok": True}
    status = ensure_native_telegram_live(
        settings={
            "TELEGRAM_BOT_TOKEN": "x",
            "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "true",
        },
        request=fake_request,
        timeout=5,
    )
    assert status["ok"] is True and status["settings_ok"] is True
    assert status["steps"] == ["ready", "discovered", "granted", "enabled", "settings_saved"]
    triples = [(m, p, b) for (m, p, b, t) in calls]
    assert ("POST", "/api/skills/telegram/grants", {"items": ["TELEGRAM_BOT_TOKEN", "subscribe_event:chat.outbound"]}) in triples
    assert ("POST", "/api/skills/telegram/toggle", {"enabled": True}) in triples
    assert (
        "POST",
        "/api/extensions/telegram/settings/save",
        {
            "TELEGRAM_COMMAND_MODE": "full_access",
            "TELEGRAM_MIRROR_MODE": "all",
            "TELEGRAM_MINIAPP_ENABLED": "on",
        },
    ) in triples
    assert all("marketplace" not in path and not path.endswith("/review") for _, path, _ in triples)
    assert all("chat.document" not in str(body) for _, _, body in triples)


def test_ensure_native_telegram_respects_disabled_auto_grant():
    from ouroboros.colab_bootstrap import ensure_native_telegram_live
    calls = []
    def fake_request(method, path, body=None, timeout=None):
        calls.append((method, path, body))
        if path == "/api/health":
            return 200, {}
        if path == "/api/extensions":
            return 200, _native_telegram_index(missing=["TELEGRAM_BOT_TOKEN"])
        return 200, {}
    status = ensure_native_telegram_live(
        settings={
            "TELEGRAM_BOT_TOKEN": "x",
            "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "false",
        },
        request=fake_request,
        timeout=5,
    )
    assert status["ok"] is False
    assert "automatic grants are disabled" in status["error"]
    assert all(not path.endswith(("/grants", "/toggle")) for _, path, _ in calls)


def test_ensure_native_telegram_settings_failure_is_not_silent():
    from ouroboros.colab_bootstrap import ensure_native_telegram_live
    def fake_request(method, path, body=None, timeout=None):
        if path == "/api/health":
            return 200, {}
        if path == "/api/extensions":
            return 200, _native_telegram_index()
        if path.endswith("/settings/save"):
            return 404, {"error": "route not found"}
        return 200, {}
    status = ensure_native_telegram_live(settings={"TELEGRAM_BOT_TOKEN": "x"}, request=fake_request, timeout=5)
    assert status["ok"] is True
    assert status.get("settings_ok") is False
    assert status.get("warning")
    assert "settings_saved" not in status["steps"]


def test_ensure_native_telegram_reports_conflict_without_disabling_peer():
    from ouroboros.colab_bootstrap import ensure_native_telegram_live
    calls = []
    def fake_request(method, path, body=None, timeout=None):
        calls.append((method, path, body))
        if path == "/api/health":
            return 200, {}
        if path == "/api/extensions":
            return 200, _native_telegram_index(conflict={
                "code": "skill_conflict",
                "skills": ["telegram-bridge"],
                "omitted": 0,
            })
        return 200, {}
    status = ensure_native_telegram_live(
        settings={"TELEGRAM_BOT_TOKEN": "x"},
        request=fake_request,
        timeout=5,
    )
    assert status["ok"] is False
    assert "telegram-bridge" in status["error"]
    assert all(not path.endswith("/toggle") for _, path, _ in calls)


def test_ensure_native_telegram_reports_server_not_ready():
    from ouroboros.colab_bootstrap import ensure_native_telegram_live
    status = ensure_native_telegram_live(request=lambda *a, **k: (503, {}), timeout=0.2)
    assert status["ok"] is False and "ready" in status["error"]


def test_ensure_native_telegram_stops_on_enable_error():
    from ouroboros.colab_bootstrap import ensure_native_telegram_live
    def fake_request(method, path, body=None, timeout=None):
        if path == "/api/health":
            return 200, {}
        if path == "/api/extensions":
            return 200, _native_telegram_index()
        if path.endswith("/toggle"):
            return 409, {"error": "cannot enable until requested key and permission grants are approved"}
        return 200, {}
    status = ensure_native_telegram_live(settings={"TELEGRAM_BOT_TOKEN": "x"}, request=fake_request, timeout=5)
    assert status["ok"] is False and "enable failed" in status["error"]


def test_ensure_native_telegram_waits_for_the_dialogue_not_for_a_clock(monkeypatch):
    """The wait follows the server's own phases: a serving core whose dialogue is not open yet is
    waited for (however long), the first dialogue_ready answer proceeds, and each phase is printed
    once. An older core without ``boot`` counts at its first 200."""
    from ouroboros.colab_bootstrap import ensure_native_telegram_live, wait_for_dialogue

    monkeypatch.setattr("ouroboros.colab_bootstrap.time.sleep", lambda _seconds: None)
    health_calls, printed = [], []
    phases = iter([(503, {})] * 3 + [(200, {"boot": {"phase": "serving", "dialogue_ready": False, "tasks_ready": False}})] * 200
                  + [(200, {"boot": {"phase": "serving", "dialogue_ready": True, "tasks_ready": False}})])

    def fake_request(method, path, body=None, timeout=None):
        if path == "/api/health":
            health_calls.append(path)
            return next(phases)
        if path == "/api/extensions":
            return 200, _native_telegram_index()
        return 200, {}

    status = ensure_native_telegram_live(settings={"TELEGRAM_BOT_TOKEN": "x"}, request=fake_request)
    assert status["ok"] is True and status["steps"][0] == "ready"
    assert len(health_calls) == 204, "every not-ready answer was waited through; nothing timed out"

    phases = iter([(200, {"boot": {"phase": "serving", "dialogue_ready": False, "tasks_ready": False}})] * 2
                  + [(200, {"boot": {"phase": "serving", "dialogue_ready": True, "tasks_ready": False}})])
    assert wait_for_dialogue(fake_request, report=printed.append)["ok"] is True
    assert printed == ["Ouroboros boot: serving (dialogue_ready=False, tasks_ready=False)",
                       "Ouroboros boot: serving (dialogue_ready=True, tasks_ready=False)"], "each phase once"
    assert wait_for_dialogue(lambda *a, **k: (200, {}))["ok"] is True, "an older core: its first answer is readiness"
    providerless = lambda *a, **k: (200, {"boot": {"phase": "ready", "dialogue_ready": False, "tasks_ready": True}})  # noqa: E731
    printed.clear()
    assert wait_for_dialogue(providerless, report=printed.append)["ok"] is True, "a providerless boot ends at ready"
    assert printed[-1].startswith("Ouroboros is ready, but its chat is not accepting messages yet")


def test_ensure_native_telegram_ends_on_a_failed_boot_or_a_dead_server(monkeypatch):
    from ouroboros.colab_bootstrap import ensure_native_telegram_live, wait_for_dialogue

    monkeypatch.setattr("ouroboros.colab_bootstrap.time.sleep", lambda _seconds: None)
    failed = lambda *a, **k: (200, {"boot": {"phase": "failed", "dialogue_ready": False, "tasks_ready": False,  # noqa: E731
                                              "error": "current-facts store not published: failed"}})
    status = ensure_native_telegram_live(settings={"TELEGRAM_BOT_TOKEN": "x"}, request=failed)
    assert status["ok"] is False and "store not published" in status["error"]

    lives = iter([True, True, False])
    status = ensure_native_telegram_live(settings={"TELEGRAM_BOT_TOKEN": "x"}, request=lambda *a, **k: (503, {}),
                                         alive=lambda: next(lives))
    assert status["ok"] is False and "exited" in status["error"]
    assert wait_for_dialogue(lambda *a, **k: (503, {}), timeout=0.0)["error"] == "server did not become ready", \
        "a caller's own bound still ends the wait"
