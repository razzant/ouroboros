"""What an installed Python package says about a source checkout's Git and about who replaces the program (#6067).

The package reaches no checkout, so a GitHub token removed in its Settings may live on in one: the save says so and how to
end it. Where the program lies decides what a package cannot do. Who says it is the administrator of a deployment policy,
or without one the package installer.
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import subprocess

import pytest

from ouroboros import config, deployment_policy
from supervisor import git_ops, git_ops_remotes, git_ops_updates
from tests.body_candidate_support import git, make_ctx, make_serving
from tests.test_packaged_installation import package as package, runs_from, settings_client  # fixture

SLUG = "example/chosen-copy"
TOKEN = "fictional-removed"


@pytest.fixture
def checkout(package, tmp_path):
    """``(folder, own, shared)``: a source checkout connected to its code copy, with the token in the application's own
    store and, from an earlier release, in Git's shared one beside an entry of the user's."""
    folder = make_serving(tmp_path)
    git(folder, "remote", "add", "origin", f"https://github.com/{SLUG}.git")
    own, shared = (folder / ".git" / name for name in ("ouroboros-code-copy.credentials", "credentials"))
    own.write_text(f"https://x-access-token:{TOKEN}@github.com/{SLUG}\n", encoding="ascii")
    shared.write_text(f"https://alice:own-secret@github.com\nhttps://x-access-token:{TOKEN}@github.com\n", encoding="ascii")
    return folder, own, shared


@pytest.mark.parametrize("named", [True, False], ids=["code copy named", "none named"])
def test_every_removal_in_a_package_says_a_checkout_may_keep_the_token(package, checkout, monkeypatch, named):
    """Remove pressed again finds nothing saved and says it too. A new token does not, nor a form whose blank changes
    nothing."""
    document = {"TOTAL_BUDGET": 25, "GITHUB_TOKEN": "fictional-older", **({"GITHUB_REPO": SLUG} if named else {})}
    client, saved = settings_client(package, monkeypatch, document)
    _folder, own, shared = checkout
    stores, started, start = (own.read_bytes(), shared.read_bytes()), [], subprocess.Popen.__init__

    def noted(self, args, *rest, **kwargs):
        started.append(pathlib.Path(os.fsdecode(args if isinstance(args, (str, bytes)) else args[0])).stem)
        return start(self, args, *rest, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", noted)
    add, remove = {"GITHUB_TOKEN": TOKEN}, {"GITHUB_TOKEN": ""}
    saves = [(add, False), (remove, True), (remove, True),
             (add, False), ({**remove, "TOTAL_BUDGET": 30}, True), ({**remove, "TOTAL_BUDGET": 35}, False)]
    with client:
        before = client.get("/api/settings").json()["_meta"]["removal_warnings"]
        answers = [client.post("/api/settings", json=body) for body, _warns in saves]
    assert list(before) == ["GITHUB_TOKEN"]
    left = before["GITHUB_TOKEN"]
    assert "git rev-parse --git-common-dir" in left and own.name in left
    for answer, (body, warns) in zip(answers, saves):
        assert answer.status_code == 200 and TOKEN not in answer.text, answer.text
        assert answer.json().get("warnings", []).count(left) == warns, f"a removal says what its question said: {body}"
    assert json.loads(saved.read_text(encoding="utf-8")) == {**document, "TOTAL_BUDGET": 35, "GITHUB_TOKEN": ""}
    assert (own.read_bytes(), shared.read_bytes()) == stores and "git" not in started


def test_the_file_it_names_is_the_copy_that_checkout_pushes_with(package, checkout, monkeypatch):
    """A start of the checkout keeps the removed token. Without the named file it has none, and a start restores none."""
    from ouroboros.server_runtime import setup_remote_if_configured

    folder, own, shared = checkout
    before = shared.read_bytes()

    def credentials_after_a_start():
        setup_remote_if_configured(config.load_settings(), logging.getLogger("test"))
        return git_ops_remotes.personal_transfer_credentials([f"https://github.com/{SLUG}.git"])

    client, _saved = settings_client(package, monkeypatch, {"GITHUB_REPO": SLUG, "GITHUB_TOKEN": TOKEN})
    with client:
        assert client.post("/api/settings", json={"GITHUB_TOKEN": ""}).status_code == 200
    runs_from(monkeypatch, folder)
    monkeypatch.setattr(git_ops, "REPO_DIR", folder)
    assert credentials_after_a_start(), "the copy the package warns of"
    (folder / git(folder, "rev-parse", "--git-common-dir") / own.name).unlink()
    assert credentials_after_a_start() == [] and not own.exists() and shared.read_bytes() == before


@pytest.mark.parametrize("managed", [False, True], ids=["package installer", "administrator"])
def test_whoever_replaces_the_package_answers_every_door(package, monkeypatch, tmp_path, managed):
    """A save that names another code copy is refused like one that clears it, before a preview the package lacks."""
    from ouroboros.gateway import github_origin
    from ouroboros.tools.preflight_review import _handle_preflight_review
    from ouroboros.update_letter import official_update_projection

    code, status, refusal = deployment_policy.PACKAGED_BODY, deployment_policy.PACKAGED_STATUS, deployment_policy.PACKAGED_REFUSAL
    if managed:
        code, status, refusal = deployment_policy.MANAGED_BODY, deployment_policy.BODY_STATUS, deployment_policy.BODY_REFUSAL
        policy = tmp_path / "admin" / "deployment-policy.json"
        policy.parent.mkdir()
        policy.write_text(json.dumps({"version": 1}), encoding="utf-8")
        monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
        deployment_policy.reset_for_tests()
    document = {"GITHUB_REPO": SLUG, "TOTAL_BUDGET": 25, "GITHUB_TOKEN": TOKEN}
    client, saved = settings_client(package, monkeypatch, document)
    parent_config = package.project / ".git" / "config"
    untouched = package.tree(), parent_config.read_bytes()
    before, another = saved.read_bytes(), {"GITHUB_REPO": "example/another"}
    with client:
        meta = client.get("/api/settings").json()["_meta"]
        assert meta["policy_state"]["packaged_installation"] == status and list(meta["removal_warnings"]) == ["GITHUB_TOKEN"]
        answers = [client.post("/api/settings", json=body) for body in (another, {**another, "TOTAL_BUDGET": 30}, {"GITHUB_REPO": ""})]
        assert saved.read_bytes() == before
        echoed = client.post("/api/settings", json={"GITHUB_REPO": SLUG, "TOTAL_BUDGET": 30})
        assert echoed.status_code == 200, echoed.text
        assert json.loads(saved.read_text(encoding="utf-8")) == {**document, "TOTAL_BUDGET": 30}
        doors = [github_origin._github_origin(None, body) for body in ({"action": "connect", "target": "example/another"},
                                                                       {"action": "local_only"})]
        said = [(each.status_code, json.loads(each.content)) for each in answers]
        said += [(each.status_code, json.loads(each.body)) for each in doors]
        assert said == [(403, {"error": refusal, "saved": False, "code": code})] * 5
        shown = github_origin._local_copy_status()
        assert (shown.status_code, json.loads(shown.body)) == (
            200, {"token_saved": True, "saved_repo": SLUG, "current": "", "local_only": False, "packaged_installation": status})
        assert (package.tree(), parent_config.read_bytes()) == untouched
        look = _handle_preflight_review(make_ctx(package.body, package.data, "main"), deterministic_only=True)
        assert look.startswith("⚠️ PACKAGED_INSTALLATION") and status in look
        assert git_ops_updates.boot_checkout_refusal(package.body) == status
        offer = {"managed_update_cache": {"available": True, "checked_head_sha": "a1" * 20, "latest_sha": "c3" * 20}}
        fact = official_update_projection("a1" * 20, drive_root=package.data, state=offer)
        assert (fact.pop("running")["sha"], fact) == ("a1" * 20, {"status": code, "how": status})

        source = tmp_path / "source"  # a checkout has the preview, an administrator's included
        runs_from(monkeypatch, source)
        monkeypatch.setattr(git_ops, "REPO_DIR", source)
        asked = client.post("/api/settings", json=another)
        assert "removal_warnings" not in client.get("/api/settings").json()["_meta"], "a checkout clears its own copy"
    assert (asked.status_code, asked.json()["code"]) == (409, "github_origin_confirmation_required")
