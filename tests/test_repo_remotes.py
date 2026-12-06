"""Code copies restore an explicit choice; token-only paths do no Git work."""

from __future__ import annotations

import logging
import os
import shlex
import subprocess

import pytest

from tests._workspace_git import git_repository


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repository(tmp_path, monkeypatch):
    from supervisor import git_ops

    repo = tmp_path / "repo"
    git_repository(repo, unborn=True)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    return repo


def unexpected(*_args, **_kwargs):
    pytest.fail("Token-only setup must not configure or fetch a code-copy remote")


@pytest.mark.parametrize("repo_slug", [None, "", "  "])
def test_token_only_server_does_not_connect(repo_slug, monkeypatch):
    from ouroboros.colab_bootstrap import CODE_COPY_WAITS_FOR_CHOICE
    from ouroboros.server_runtime import setup_remote_if_configured
    from supervisor import git_ops

    monkeypatch.setattr(git_ops, "configure_personal_remote", unexpected)
    setup_remote_if_configured({"GITHUB_TOKEN": "fake-token", "GITHUB_REPO": repo_slug}, logging.getLogger(__name__))
    assert CODE_COPY_WAITS_FOR_CHOICE is True  # what the Colab cell reads before it starts this server with a token


@pytest.mark.parametrize("repo_slug", [None, "", "  "])
def test_token_only_colab_does_not_connect_or_fetch(repo_slug, tmp_path, monkeypatch):
    from ouroboros import colab_bootstrap
    from supervisor import git_ops

    monkeypatch.setattr(git_ops, "init", unexpected)
    monkeypatch.setattr(git_ops, "configure_personal_remote", unexpected)
    monkeypatch.setattr(colab_bootstrap, "_ff_to_origin_if_ahead", unexpected)
    settings = {"GITHUB_TOKEN": "fake-token", "GITHUB_REPO": repo_slug}
    result = colab_bootstrap.configure_colab_personal_origin(tmp_path / "unused", tmp_path / "data", settings)
    assert result["ok"] and not result["restored_from_origin"] and not result["repo"]
    assert settings["GITHUB_REPO"] == repo_slug


def test_colab_only_restores_the_previously_chosen_copy(tmp_path, monkeypatch):
    from ouroboros import colab_bootstrap
    from supervisor import git_ops

    calls = []
    repo, data = tmp_path / "repo", tmp_path / "data"
    monkeypatch.setattr(git_ops, "init", lambda *_a, **_k: None)

    def configure(slug, token):
        calls.append((slug, token))
        return True, "ok", slug

    monkeypatch.setattr(git_ops, "configure_personal_remote", configure)
    monkeypatch.setattr(colab_bootstrap, "_ff_to_origin_if_ahead", lambda *a: calls.append(a) or True)
    settings = {"GITHUB_TOKEN": "fake-token", "GITHUB_REPO": "example/prior-copy"}
    result = colab_bootstrap.configure_colab_personal_origin(repo, data, settings, branch="development")
    assert calls == [("example/prior-copy", "fake-token"), (repo, "development", "example/prior-copy")]
    assert result == {"ok": True, "message": "ok", "repo": "example/prior-copy", "restored_from_origin": True}
    assert settings["GITHUB_REPO"] == "example/prior-copy"


@pytest.mark.parametrize("value", ["", "razzant/ouroboros", "https://github.com/joi-lab/ouroboros.git"])
def test_boot_remote_does_not_use_missing_or_official_slug(value, repository):
    from supervisor import git_ops

    assert git_ops.configure_personal_remote(value, "fake-token")[0] is False
    assert git(repository, "remote") == ""


def test_boot_preserves_matching_ssh_origin_without_rewriting_it(repository):
    from supervisor import git_ops

    url = "git@github.com:example/chosen-copy.git"
    git(repository, "remote", "add", "origin", url)
    assert git_ops.configure_personal_remote("example/chosen-copy", "fake-token")[0] is True
    assert git(repository, "remote", "get-url", "origin") == url
    assert git(repository, "remote") == "origin"


def test_boot_wont_repoint_an_existing_different_personal_origin(repository):
    from supervisor import git_ops

    git(repository, "remote", "add", "origin", "example/code")  # Git local path, even if it looks like a slug.
    assert git_ops.configure_personal_remote("example/code", "fake-token")[0] is False
    assert git(repository, "remote", "get-url", "origin") == "example/code"


def test_boot_saved_destination_restores_origin_but_keeps_update_source(repository):
    from supervisor import git_ops

    official = "https://github.com/razzant/ouroboros.git"
    git(repository, "remote", "add", "origin", official)
    assert git_ops.configure_personal_remote("example/chosen-copy", "fake-token")[0] is True
    assert git(repository, "remote", "get-url", "origin") == "https://github.com/example/chosen-copy.git"
    assert git(repository, "remote", "get-url", "managed").removesuffix(".git") == official.removesuffix(".git")


def test_resolved_git_push_address_must_not_rewrite_confirmed_copy(repository):
    from ouroboros.repo_remotes import check_github_origin_url

    git(repository, "config", "url.https://mirror.example/.pushInsteadOf", "https://github.com/")
    with pytest.raises(ValueError, match="rewrites"):
        check_github_origin_url(repository, "example/code")
    assert git(repository, "remote") == ""


def test_clone_default_cannot_receive_automatic_publication(repository, monkeypatch):
    from supervisor import git_ops

    git(repository, "remote", "add", "origin", "https://github.com/razzant/ouroboros.git")
    monkeypatch.setattr(git_ops, "_git_network_bounded", unexpected)
    ok, message = git_ops.push_to_remote()
    assert not ok and "No separate code copy" in message


@pytest.mark.parametrize("push_url,reason", [
    ("https://reader@github.com/Razzant/Ouroboros.GIT", "No separate code copy"),
    ("ssh://git@ssh.github.com:443/razzant/ouroboros.git", "No separate code copy"),
    ("git@github.com:joi-lab/ouroboros", "No separate code copy"),  # a former official home
    ("git@updates.example.test:team/mirror", "No separate code copy"),  # the configured source, spelled over SSH
    ("git@work:razzant/ouroboros.git", "No separate code copy"),
    ("git@work:example/chosen-copy.git", ""),
    ("mine:ouroboros", "No separate code copy"),  # what Git's own rewrite resolves to the update source
    ("git@updates.example.test:team/my-copy.git", ""),  # any other remote the owner set up stays a code copy
    ("https://updates.example.test:443/team/mirror", "No separate code copy"),  # the source's own default port
    ("ssh://git@updates.example.test:2222/team/mirror.git", "No separate code copy"),  # SSH is judged by its path
    ("https://updates.example.test:8443/team/mirror.git", ""),  # another server on that host
    ("https://github.com/example/ouroboros.git", ""),
    ("razzant/ouroboros", ""),  # a local path, not GitHub
])
def test_every_automatic_push_judges_the_address_git_would_use(push_url, reason, repository, monkeypatch):
    from supervisor import git_ops, git_ops_remotes

    monkeypatch.setattr(git_ops, "managed_update_remote_url", lambda *_a: "https://updates.example.test/team/mirror.git")
    git(repository, "config", "url.https://github.com/razzant/.insteadOf", "mine:")
    git(repository, "remote", "add", "origin", "https://github.com/example/fetch-only.git")
    git(repository, "remote", "set-url", "--push", "origin", push_url)
    refusal = git_ops_remotes.publication_refusal()
    assert (reason in refusal) if reason else refusal == ""


@pytest.mark.parametrize("source,push,allowed", [
    ("ssh://git@git.example.test:22/team/mirror.git", "git+ssh://git@git.example.test:2202/team/mirror.git", True),
    ("ssh+git://git@git.example.test:2202/team/mirror.git", "ssh://git@git.example.test:2202/team/mirror.git", False),
    ("ssh://git@git.example.test:2202/team/mirror.git", "git@git.example.test:team/mirror.git", False),
    ("ssh://git@mirror:2202/team/mirror.git", "ssh://git@copy:2203/team/mirror.git", False),
    ("https://github.com/razzant/ouroboros", "git+ssh://git@work/razzant/ouroboros.git", False),
    ("https://github.com/razzant/ouroboros", "ssh+git://git@work/razzant/ouroboros.git", False),
])
def test_publication_respects_explicit_ssh_ports_without_guessing_aliases(source, push, allowed, repository, monkeypatch):
    from supervisor import git_ops, git_ops_remotes

    monkeypatch.setattr(git_ops, "managed_update_remote_url", lambda *_a: source)
    git(repository, "remote", "add", "origin", push)
    observed, refusal = git_ops_remotes.publication_choice()
    assert observed.push == (push,)
    assert (not refusal) is allowed


@pytest.mark.parametrize("first,second,same", [
    # One server however Git spells it: user, scheme, the scheme's own port, SCP form, `.git`, host case.
    ("https://reader@git.example.test/team/app.git", "ssh://git@git.example.test/team/app", True),
    ("https://git.example.test:443/team/app", "http://GIT.example.test:80/team/app.git", True),
    ("ssh://git@git.example.test:22/team/app.git", "git@git.example.test:team/app.git", True),
    ("git://git.example.test:9418/team/app", "https://git.example.test/team/app", True),
    ("ssh://git@ssh.github.com:443/Owner/App.git", "https://github.com/owner/app", True),  # GitHub's SSH over 443
    # Another port on the same host is another server.
    ("https://git.example.test:8443/team/app.git", "https://git.example.test/team/app.git", False),
    ("https://git.example.test:8443/team/app", "https://git.example.test:9443/team/app", False),
    ("ssh://git@git.example.test:2222/team/app.git", "git@git.example.test:team/app.git", False),
    ("ssh://git@git.example.test:2222/team/app.git", "https://git.example.test/team/app.git", False),
])
def test_same_repository_reads_a_port_other_than_the_default_as_another_server(first, second, same, tmp_path):
    from ouroboros.repo_remotes import same_repository

    assert same_repository(first, second, tmp_path) is same
    assert same_repository(second, first, tmp_path) is same


@pytest.mark.parametrize("host", ["github.com", "update-alias"])
def test_a_saved_copy_that_is_the_configured_update_source_is_not_restored(repository, monkeypatch, host):
    from supervisor import git_ops, git_ops_remotes

    monkeypatch.setattr(git_ops, "managed_update_remote_url", lambda *_a: f"git@{host}:team/fork.git")
    ok, message, _ = git_ops.configure_personal_remote("Team/fork", "fictional-token")
    assert not ok and "update repository" in message and git(repository, "remote") == ""
    assert git_ops_remotes.copy_target_refusal("Team/other") == ""


def test_only_on_this_computer_stops_pushes_and_keeps_git_until_a_copy_is_confirmed(repository, monkeypatch):
    from ouroboros.repo_remotes import origin_endpoints
    from ouroboros.server_runtime import setup_remote_if_configured
    from supervisor import git_ops, git_ops_remotes

    monkeypatch.setattr(git_ops, "_git_network_bounded", unexpected)
    git(repository, "remote", "add", "origin", CHOSEN)
    git(repository, "remote", "add", "managed", "https://updates.example.test/mirror")
    git(repository, "config", "branch.master.remote", "origin")
    git(repository, "config", "credential.helper", "osxkeychain")
    before = git(repository, "config", "--local", "--list").splitlines()
    assert git_ops_remotes.publication_refusal() == ""
    assert git_ops_remotes.keep_code_local() == (True, "")
    assert git_ops.push_to_remote() == (False, "Automatic pushes are off; the code stays on this computer")
    assert set(before) < set(git(repository, "config", "--local", "--list").splitlines())  # nothing else was touched
    # Neither a start without a saved choice nor a restore of one turns them on; a confirmation does.
    setup_remote_if_configured({"GITHUB_TOKEN": "fictional-token", "GITHUB_REPO": ""}, logging.getLogger(__name__))
    restored = git_ops.configure_personal_remote("example/chosen-copy", "fictional-token")
    assert restored[0] and not restored[2] and not (repository / ".git" / "credentials").exists()
    assert git_ops_remotes.publication_refusal()
    assert git_ops.configure_personal_remote(
        "example/chosen-copy", "fictional-token", expected=origin_endpoints(repository))[0] is True
    assert git_ops_remotes.publication_refusal() == ""


def test_stale_copy_name_cannot_restore_after_local_only_without_origin(repository, monkeypatch):
    from ouroboros import colab_bootstrap
    from ouroboros.repo_remotes import OriginEndpoints, automatic_push_off, origin_endpoints
    from ouroboros.server_runtime import setup_remote_if_configured
    from supervisor import git_ops, git_ops_remotes

    mirror = "https://updates.example.test/mirror"
    git(repository, "remote", "add", "managed", mirror)
    assert git_ops_remotes.keep_code_local() == (True, "")
    assert automatic_push_off(repository) and origin_endpoints(repository) == OriginEndpoints()
    monkeypatch.setattr(git_ops, "init", lambda *_a, **_k: None)
    monkeypatch.setattr(colab_bootstrap, "_ff_to_origin_if_ahead", unexpected)
    settings = {"GITHUB_REPO": "example/stale-copy", "GITHUB_TOKEN": "fictional-token"}
    with monkeypatch.context() as restoring:
        restoring.setattr(git_ops, "configure_remote", unexpected)
        setup_remote_if_configured(settings, logging.getLogger(__name__))
        result = colab_bootstrap.configure_colab_personal_origin(repository, repository.parent / "data", settings)
    assert result["ok"] and not result["repo"] and not result["restored_from_origin"]
    assert git(repository, "remote") == "managed" and not (repository / ".git" / "credentials").exists()

    ok, message, resolved = git_ops.configure_personal_remote(
        "example/chosen-copy", "fictional-token", expected=origin_endpoints(repository))
    assert ok and resolved == "example/chosen-copy", message
    assert not automatic_push_off(repository) and git_ops_remotes.publication_refusal() == ""
    assert git(repository, "remote", "get-url", "origin") == CHOSEN
    assert git(repository, "remote", "get-url", "managed") == mirror


CHOSEN = "https://github.com/example/chosen-copy.git"


@pytest.mark.parametrize("case,origin,stored", [
    ("connected", CHOSEN, True),
    ("username", "https://reader@github.com/example/chosen-copy.git", True),
    ("ssh", "git@github.com:example/chosen-copy.git", False),  # SSH pushes with its own key
    ("other", "https://github.com/example/other-copy.git", False),  # a token save never repoints another origin
    ("absent", None, False),  # nor connects one: the code-copy page does that after a preview
    ("moved", None, True),  # read as connected, gone before the write: still no remote, only the credential
    ("refused", CHOSEN, False),  # Git's store file cannot be written: the save says so, without the token
])
def test_a_rotated_token_reaches_only_the_connected_chosen_copy(case, origin, stored, repository, monkeypatch):
    from types import SimpleNamespace

    from ouroboros.gateway import settings
    from ouroboros.repo_remotes import OriginEndpoints
    from supervisor import git_ops, git_ops_remotes, queue, state

    monkeypatch.setattr(state, "refresh_budget_from_settings", lambda _settings: None)
    monkeypatch.setattr(queue, "refresh_timeouts_from_settings", lambda _settings: None)
    monkeypatch.setattr(git_ops, "_git_network_bounded", unexpected)
    if origin:
        git(repository, "remote", "add", "origin", origin)
    credentials = repository / ".git" / "ouroboros-code-copy.credentials"
    if case == "moved":
        monkeypatch.setattr(git_ops_remotes, "origin_endpoints", lambda _repo: OriginEndpoints((CHOSEN,), (CHOSEN,)))
    if case == "refused":
        credentials.mkdir()
    current = {"GITHUB_REPO": "example/chosen-copy", "GITHUB_TOKEN": "fictional-new-token"}
    warnings = settings._apply_settings_save_side_effects(SimpleNamespace(), current, current, ["GITHUB_TOKEN"])
    assert warnings == ([] if case != "refused" else [
        "Git could not store the new token for the GitHub code copy; its pushes may still use the previous one."])
    assert credentials.is_file() is stored
    if stored:
        assert credentials.read_text(encoding="utf-8") == "https://x-access-token:fictional-new-token@github.com/example/chosen-copy\n"
    assert git(repository, "remote") == ("origin" if origin else "")
    assert not origin or git(repository, "remote", "get-url", "origin") == origin


def test_token_without_a_prior_git_store_has_nothing_to_rotate(tmp_path, monkeypatch):
    from supervisor import git_ops, git_ops_remotes

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    for token, previous in [("fixture", ""), ("fixture", "old-fixture"), ("", "fixture")]:
        assert git_ops_remotes.refresh_personal_remote_token("", token, previous) == (True, "")
    assert list(tmp_path.iterdir()) == []


OTHERS = ["https://alice:own-secret@github.com", "https://x-access-token:elsewhere@gitlab.example"]


@pytest.mark.parametrize("token,left", [("fictional-new", ["https://x-access-token:fictional-new@github.com"]), ("", [])])
def test_a_rotated_or_removed_token_touches_only_the_applications_matching_entry(token, left, repository):
    from supervisor import git_ops_remotes

    credentials = repository / ".git" / "credentials"
    stored = [OTHERS[0], "https://x-access-token:fictional-old@github.com", OTHERS[1]]
    credentials.write_bytes(("\r\n".join(stored) + "\r\n").encode("ascii"))
    changed = ["GITHUB_TOKEN"]  # no copy is connected: only the retired token's own entry follows
    assert git_ops_remotes.follow_settings_save({"GITHUB_TOKEN": token}, {"GITHUB_TOKEN": "unrelated"}, changed) == []
    assert credentials.read_text(encoding="utf-8").splitlines() == stored
    assert git_ops_remotes.follow_settings_save({"GITHUB_TOKEN": token}, {"GITHUB_TOKEN": "fictional-old"}, changed) == []
    assert credentials.read_bytes() == (OTHERS[0] + "\r\n" + "".join(row + "\n" for row in left) + OTHERS[1] + "\r\n").encode("ascii")
    assert git(repository, "remote") == ""


@pytest.mark.parametrize("legacy_busy", [False, True])
def test_clear_app_store_after_partial_rotation_keeps_unrelated_legacy_rows(repository, legacy_busy):
    from supervisor import git_ops_remotes as remotes

    legacy = repository / ".git" / "credentials"
    app = legacy.with_name("ouroboros-code-copy.credentials")
    other = b"https://x-access-token:fictional-other@github.com\r\n"
    ours = b"https://x-access-token:fictional-new@github.com\n"
    legacy.write_bytes(other + ours)
    app.write_bytes(b"https://x-access-token:fictional-stale@github.com/example/chosen-copy\n")
    if legacy_busy:
        legacy.with_suffix(".lock").touch()

    ok, warning = remotes.refresh_personal_remote_token("example/chosen-copy", "", "fictional-new")

    assert not app.read_bytes()
    assert ok is not legacy_busy
    assert legacy.read_bytes() == (other + ours if legacy_busy else other)
    assert bool(warning) is legacy_busy and "fictional-" not in warning


def test_single_legacy_helper_survives_rotation_until_removal(repository):
    from supervisor import git_ops_remotes as remotes

    legacy = repository / ".git" / "credentials"
    helper = f"store --file={shlex.quote(legacy.as_posix())}"
    git(repository, "config", "--local", "--add", "credential.helper", "cache")
    git(repository, "config", "--local", "--add", "credential.helper", helper)
    legacy.write_bytes(b"https://x-access-token:fixture-old@github.com\n")
    git(repository, "remote", "add", "origin", CHOSEN)
    assert remotes.refresh_personal_remote_token("", "fixture-new", "fixture-old") == (True, "")
    assert legacy.read_bytes() == b"https://x-access-token:fixture-new@github.com\n"
    assert git(repository, "config", "--local", "--get-all", "credential.helper").splitlines() == ["cache", helper]
    assert remotes.personal_transfer_credentials([CHOSEN]) == []
    assert remotes.refresh_personal_remote_token("", "", "fixture-new") == (True, "")
    assert not legacy.read_bytes()
    assert git(repository, "config", "--local", "--get-all", "credential.helper") == "cache"


@pytest.mark.parametrize("record", [b"", b"https://x-access-token:fixture@github.com\n",
                                    b"https://x-access-token:fixture@github.com/team/other\n"])
def test_unmatched_app_store_leaves_git_helpers_in_place(repository, record):
    from supervisor.git_ops_remotes import personal_transfer_credentials

    (repository / ".git" / "ouroboros-code-copy.credentials").write_bytes(record)
    assert personal_transfer_credentials([CHOSEN]) == []


def test_confirmed_https_fetch_with_ssh_push_uses_only_fetch_credentials(repository):
    from ouroboros.repo_remotes import origin_endpoints
    from supervisor import git_ops_remotes as remotes

    git(repository, "remote", "add", "origin", CHOSEN)
    git(repository, "remote", "set-url", "--push", "origin", "git@github.com:example/chosen-copy.git")
    endpoints = origin_endpoints(repository)
    assert remotes.configure_personal_remote("example/chosen-copy", "fixture", expected=endpoints)[0]
    assert remotes.personal_transfer_credentials(endpoints.fetch)
    assert remotes.personal_transfer_credentials(endpoints.push) == []
    assert origin_endpoints(repository) == endpoints


def test_bound_copy_never_transfers_with_a_password_in_the_git_address(repository, monkeypatch):
    from ouroboros.repo_remotes import origin_endpoints
    from supervisor import git_ops, git_ops_remotes as remotes

    slug = "example/chosen-copy"
    git(repository, "remote", "add", "origin", CHOSEN)
    git(repository, "remote", "add", "managed", "https://updates.example.test/mirror")
    assert remotes.configure_personal_remote(slug, "fictional-app-token", expected=origin_endpoints(repository))[0]
    scoped = remotes.personal_transfer_credentials((CHOSEN,))
    assert f"http.{CHOSEN}.followRedirects=false" in scoped
    placeholder = CHOSEN.replace("https://", "https://x-access-token@")
    assert remotes.personal_transfer_credentials((placeholder,)) == scoped
    assert f"http.{placeholder}.followRedirects=false" in scoped

    manual = CHOSEN.replace("https://", "https://reader:fixture-password@")
    git(repository, "remote", "set-url", "origin", manual)
    endpoints = origin_endpoints(repository)
    monkeypatch.setattr(git_ops, "_git_network_bounded", unexpected)
    restored = remotes.configure_personal_remote(slug, "fictional-app-token")
    pushed = git_ops.push_to_remote()
    assert not restored[0] and "contains a password" in restored[1]
    assert not pushed[0] and "contains a password" in pushed[1]
    with pytest.raises(ValueError, match="contains a password"):
        remotes.personal_transfer_credentials(endpoints.fetch[:1])  # the Colab restore seam
    assert "fixture-password" not in restored[1] + pushed[1]
    assert origin_endpoints(repository) == endpoints

    assert remotes.refresh_personal_remote_token(slug, "", "fictional-app-token") == (True, "")
    assert remotes.publication_choice() == (endpoints, "")
    assert remotes.personal_transfer_credentials(endpoints.push) == []  # manual Git configuration only


def test_interrupted_app_writer_can_recover_and_busy_git_lock_stays(repository, monkeypatch):
    from ouroboros import platform_layer
    from supervisor import git_ops_remotes as remotes

    app = repository / ".git" / "ouroboros-code-copy.credentials"
    abandoned = app.with_name("ouroboros-code-copy-credential-writer.lock")
    abandoned.write_bytes(b"pid=97531 ts=0\n")
    monkeypatch.setattr(platform_layer, "pid_is_alive", lambda pid: pid != 97531)
    git(repository, "remote", "add", "origin", CHOSEN)
    assert remotes._configure_credential_helper("example/chosen-copy", "fixture")
    assert not abandoned.exists() and remotes.personal_transfer_credentials([CHOSEN])

    legacy = app.with_name("credentials")
    legacy.write_bytes(b"https://x-access-token:fixture-old@github.com\n")
    busy = app.with_name("credentials.lock")
    busy.write_bytes(b"reserved")
    assert not remotes.refresh_personal_remote_token("", "fixture-new", "fixture-old")[0]
    assert busy.read_bytes() == b"reserved"
    assert legacy.read_bytes() == b"https://x-access-token:fixture-old@github.com\n"


@pytest.mark.skipif(os.name != "nt", reason="Windows owner-only DACL")
def test_windows_protects_both_git_stores_before_first_write(repository, monkeypatch):
    from ouroboros import platform_layer, utils
    from supervisor import git_ops_remotes as remotes

    protected = set()
    writes = []
    restrict = platform_layer.restrict_to_owner
    write = utils._write_fd_fully

    def protect(path):
        assert os.stat(path).st_size == 0
        restrict(path)
        protected.add(os.fspath(path))

    def write_protected(fd, content, path):
        assert os.fspath(path) in protected
        writes.append(content)
        return write(fd, content, path)

    legacy = repository / ".git" / "credentials"
    legacy.write_bytes(b"https://x-access-token:fixture-old@github.com\n")
    monkeypatch.setattr(platform_layer, "restrict_to_owner", protect)
    monkeypatch.setattr(utils, "_write_fd_fully", write_protected)
    remotes._write_credential(legacy, "fixture-new", "fixture-old", legacy=True)
    app = legacy.with_name("ouroboros-code-copy.credentials")
    remotes._write_credential(app, "fixture-new", slug="example/chosen-copy")
    assert writes == [legacy.read_bytes(), app.read_bytes()]
    assert all(b"fixture-new" in content for content in writes)

    def dacl(path):
        import ctypes
        from ctypes import wintypes
        adv = ctypes.WinDLL("advapi32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get = adv.GetFileSecurityW
        get.restype = wintypes.BOOL
        get.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID,
                        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        to_sddl = adv.ConvertSecurityDescriptorToStringSecurityDescriptorW
        to_sddl.restype = wintypes.BOOL
        to_sddl.argtypes = [wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                            ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(wintypes.ULONG)]
        k32.LocalFree.restype = wintypes.HLOCAL
        k32.LocalFree.argtypes = [wintypes.HLOCAL]
        needed = wintypes.DWORD()
        get(str(path), 0x4, None, 0, ctypes.byref(needed))  # DACL_SECURITY_INFORMATION
        if not needed.value:
            raise ctypes.WinError(ctypes.get_last_error())
        buf = ctypes.create_string_buffer(needed.value)
        if not get(str(path), 0x4, ctypes.cast(buf, wintypes.LPVOID), needed.value, ctypes.byref(needed)):
            raise ctypes.WinError(ctypes.get_last_error())
        text = wintypes.LPWSTR()
        if not to_sddl(ctypes.cast(buf, wintypes.LPVOID), 1, 0x4, ctypes.byref(text), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return text.value
        finally:
            k32.LocalFree(ctypes.cast(text, wintypes.HLOCAL))

    for installed in (legacy, app):
        flags, _, ace = dacl(installed).partition("(")
        assert flags.startswith("D:") and "P" in flags[2:] and ace == "A;;FA;;;OW)", installed.name


def test_selected_https_copy_preserves_other_entries_at_connect_rotate_and_clear(repository):
    from ouroboros.repo_remotes import origin_endpoints
    from supervisor import git_ops, git_ops_remotes

    git(repository, "remote", "add", "origin", CHOSEN)
    path = repository / ".git" / "credentials"
    unrelated = b"https://x-access-token:fictional-independent@github.com\r\n"
    path.write_bytes(unrelated)
    slug = "example/chosen-copy"
    assert git_ops.configure_personal_remote(slug, "fictional-before", expected=origin_endpoints(repository))[0]
    own = path.with_name("ouroboros-code-copy.credentials")
    assert own.read_bytes() == b"https://x-access-token:fictional-before@github.com/example/chosen-copy\n"
    assert path.read_bytes() == unrelated
    assert git_ops_remotes.refresh_personal_remote_token(slug, "fictional-after", "fictional-before")[0]
    assert own.read_bytes() == b"https://x-access-token:fictional-after@github.com/example/chosen-copy\n"
    assert path.read_bytes() == unrelated
    assert git_ops_remotes.refresh_personal_remote_token(slug, "", "fictional-after")[0]
    assert not own.read_bytes() and path.read_bytes() == unrelated


@pytest.mark.parametrize("shared_store", [False, True], ids=["empty-legacy", "manual-legacy"])
def test_the_credential_is_found_by_git_in_a_linked_worktree_under_a_spaced_path(tmp_path, monkeypatch, shared_store):
    from ouroboros.repo_remotes import origin_endpoints
    from supervisor import git_ops, git_ops_remotes

    profile = tmp_path / "profile"
    profile.mkdir()
    for key in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(profile))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(profile / ".gitconfig"))
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    for key in ("GIT_ASKPASS", "SSH_ASKPASS", "GIT_CONFIG_COUNT"):
        monkeypatch.delenv(key, raising=False)
    main = git_repository(tmp_path / "with space", identity=True)
    foreign = profile / "fixture-store"
    other = b"https://reader:fixture-independent@github.com\n"
    foreign.write_bytes(other)
    helper = f"store --file={shlex.quote(foreign.as_posix())}"
    git(main, "config", "credential.helper", helper)
    legacy = main / ".git" / "credentials"
    legacy_entry = b"https://writer:fixture-legacy@github.com\n"
    if shared_store:
        legacy.write_bytes(legacy_entry + b"https://x-access-token:fictional-token@github.com\n")
    legacy_helper = f"store --file={shlex.quote(legacy.as_posix())}" if shared_store else f"store --file={legacy}"
    git(main, "config", "--add", "credential.helper", legacy_helper)
    url = "https://reader@github.com/example/chosen-copy.git"
    git(main, "remote", "add", "origin", url)
    linked = tmp_path / "linked copy"
    git(main, "worktree", "add", "-q", "-b", "linked", str(linked))
    monkeypatch.setattr(git_ops, "REPO_DIR", linked)
    for _again in range(2):
        assert git_ops._configure_credential_helper("example/chosen-copy", "fictional-token")
    helpers = git(main, "config", "--local", "--get-all", "credential.helper").splitlines()
    assert helpers == ([helper, legacy_helper] if shared_store else [helper])
    endpoints = origin_endpoints(linked)
    config = git_ops_remotes.personal_transfer_credentials(endpoints.fetch)
    assert config and config == git_ops_remotes.personal_transfer_credentials(endpoints.push)
    assert all("fictional-token" not in entry for entry in config)
    assert git_ops_remotes.personal_transfer_credentials(["https://github.com/example/another-copy.git"]) == []
    options = [word for pair in config for word in ("-c", pair)]

    def credential(config, action, fields):
        return subprocess.run(["git", *config, "credential", action], cwd=linked, capture_output=True, check=True,
                              input=(fields + "\n\n").encode("ascii")).stdout.decode("ascii")

    assert "password=fixture-independent" in credential([], "fill", f"url={url}")
    if shared_store:
        assert "password=fixture-legacy" in credential([], "fill", "url=https://writer@github.com/example/chosen-copy.git")
    answer = credential(options, "fill", f"url={url}")
    assert "password=fictional-token" in answer
    own = main / ".git" / "ouroboros-code-copy.credentials"
    before = own.read_bytes()
    credential(options, "approve", f"url={url}\npassword=fictional-token")
    if shared_store:
        assert legacy.read_bytes() == legacy_entry
    assert foreign.read_bytes() == other and own.read_bytes() == before
    if os.name != "nt":
        assert own.stat().st_mode & 0o077 == 0


def test_a_connected_origin_without_its_credential_is_a_named_partial_result(repository):
    from supervisor import git_ops

    git(repository, "remote", "add", "managed", "https://updates.example.test/mirror")
    (repository / ".git" / "ouroboros-code-copy.credentials").mkdir()
    ok, message, _ = git_ops.configure_personal_remote("example/chosen-copy", "fictional-token")
    assert not ok and "origin is now example/chosen-copy" in message and "fictional-token" not in message
    assert git(repository, "remote", "get-url", "origin") == CHOSEN


@pytest.mark.parametrize("value,slug", [
    ("example/code", "example/code"), ("https://me@github.com/example/code.GIT", "example/code"),
    ("git@github.com:/example/code/", "example/code"), ("https://github.com/example/code/tree/main", ""),
    ("https://example.test/example/code", ""), ("example", ""),
    ("org_shortcode/code", "org_shortcode/code"), ("org_shortcode/code/tree/main", ""),
    ("https://github.com/org_shortcode/code.git", "org_shortcode/code"), ("org_shortcode/..", ""),
])
def test_github_identity_of_what_a_person_types(value, slug):
    from ouroboros.repo_remotes import github_repo_slug

    assert github_repo_slug(value) == slug
    assert github_repo_slug("example/code.git", allow_url=False) == ""  # GitHub would create another name
