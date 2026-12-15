"""Target-bound passive managed-update cache regressions."""

import pytest

import ouroboros.gateway.control as control
import supervisor.git_ops as git_ops


CURRENT = "a" * 40
LATEST = "b" * 40


def _wire(monkeypatch, tmp_path, *, cache_channel="stable", cache_ref="refs/ouroboros-managed/tags/v6.87.5", ancestor=False):
    import ouroboros.update_channels as update_channels
    from tests._workspace_git import git_repository

    repo = git_repository(tmp_path / "repo")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setenv("OUROBOROS_REPO_DIR", str(repo))
    monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: CURRENT)

    monkeypatch.setattr(update_channels, "get_update_channel", lambda settings=None: "stable")
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {"managed_remote_name": "managed"})
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: name in (None, "managed"))
    monkeypatch.setattr(git_ops, "managed_branch_defaults", lambda: ("ouroboros", "ouroboros-stable"))
    monkeypatch.setattr(
        git_ops,
        "_resolve_managed_update_target",
        lambda *_args: ("refs/ouroboros-managed/tags/v6.87.5", LATEST, ""),
    )
    monkeypatch.setattr(
        git_ops,
        "load_state",
        lambda: {
            "managed_update_cache": {
                "remote": "managed",
                "remote_branch": "main",
                "target_ref": cache_ref,
                "update_channel": cache_channel,
                "available": True,
                "safe_to_apply": True,
                "latest_sha": LATEST,
                "latest_short_sha": LATEST[:8],
                "latest_message": "release",
                "behind": 1,
                "ahead": 0,
                "checked_at": "2026-08-03T00:00:00Z",
            }
        },
    )

    def fake_git_capture(cmd):
        if cmd[:3] == ["git", "remote", "get-url"]:
            return 0, "https://github.com/razzant/ouroboros", ""
        if cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return 0, "ouroboros", ""
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, CURRENT, ""
        if cmd == ["git", "--no-optional-locks", "status", "--porcelain"]:
            return 0, "", ""
        if cmd[:3] == ["git", "merge-base", "--is-ancestor"]:
            return (0 if ancestor else 1), "", ""
        if cmd[:4] == ["git", "rev-list", "--left-right", "--count"]:
            return 0, "0 1", ""
        if cmd == ["git", "show", f"{LATEST}:VERSION"]:
            return 0, "6.87.5", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)
    monkeypatch.setattr(control, "get_version", lambda: "6.87.5")

    # The passive read compares HEAD with the cached tip through ``update_source.probe_readers``: the
    # serving checkout read, with the probe's objects lent to that one child, never a fetch. That reader
    # runs Git itself rather than passing through ``git_capture``, so both of its readers are pointed
    # at this one scripted Git; otherwise the comparison would run real Git against invented SHAs.
    reader_commands: list = []

    def scripted_reader(cmd):
        # Through the module attribute, so a test that replaces ``git_capture`` afterwards
        # replaces the lent reader's Git too.
        reader_commands.append(cmd)
        return git_ops.git_capture(cmd)

    monkeypatch.setattr(git_ops._update_source, "probe_readers", lambda: (scripted_reader, scripted_reader))
    monkeypatch.setattr(git_ops._update_source, "read_serving_git", lambda cmd, **_kw: git_ops.git_capture(cmd))
    return reader_commands


def test_passive_status_uses_cache_only_for_same_target_identity(monkeypatch, tmp_path):
    reads = _wire(monkeypatch, tmp_path)

    status = git_ops.compute_managed_update_status(fetch=False)

    assert status["available"] is True
    assert status["latest_sha"] == LATEST
    assert status["from_cache"] is True
    # Reads only: the lent reader compares HEAD with the cached tip; it never fetches, resolves in the
    # probe's store or writes.
    assert {cmd[1] for cmd in reads} == {"merge-base", "rev-list"}


@pytest.mark.parametrize("fetch", [False, True])
def test_channel_and_branch_share_one_settings_read(monkeypatch, tmp_path, fetch):
    import ouroboros.update_channels as update_channels

    _wire(monkeypatch, tmp_path)
    channels = iter(["development", "stable"])
    monkeypatch.setattr(update_channels, "get_update_channel", lambda settings=None: next(channels))
    monkeypatch.setattr(git_ops, "ensure_official_update_remote", lambda *, git_deadline=None: (True, ""))
    fetched = []
    monkeypatch.setattr(git_ops, "git_fetch_bounded", lambda remote, **kw: fetched.append(kw) or (0, "", ""))
    monkeypatch.setattr(git_ops, "_has_remote", lambda remote: True)
    resolutions = []

    def resolve(remote, branch, ref, channel):
        resolutions.append((remote, branch, ref, channel))
        return "", "", "no local target"

    monkeypatch.setattr(git_ops, "_resolve_managed_update_target", resolve)
    status = git_ops.compute_managed_update_status(fetch=fetch)
    assert resolutions == [("managed", "ouroboros", "managed/ouroboros", "development")]
    assert (status["remote_branch"], status["update_channel"]) == ("ouroboros", "development")
    assert list(channels) == ["stable"]
    assert fetched == ([{"update_channel": "development"}] if fetch else [])  # the fetch is pinned to the resolved channel


def test_passive_status_rejects_cache_from_previous_channel(monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path, cache_channel="qa", cache_ref="managed/ouroboros-stable")

    status = git_ops.compute_managed_update_status(fetch=False)

    assert status["available"] is False
    assert status.get("from_cache") is not True


def test_passive_status_rejects_consumed_target(monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path, ancestor=True)

    status = git_ops.compute_managed_update_status(fetch=False)

    assert status["available"] is False
    assert status.get("from_cache") is not True


def test_payload_reads_version_from_pinned_sha(monkeypatch):
    monkeypatch.setattr(
        git_ops,
        "compute_managed_update_status",
        lambda fetch=False, **_: {"latest_sha": LATEST, "target_ref": "managed/main"},
    )
    seen = []

    def fake_read(cmd, *, extra_objects, no_fetch=False):
        seen.append((cmd, no_fetch))
        return 0, "6.87.5", ""

    monkeypatch.setattr(git_ops._update_source, "read_serving_git", fake_read)
    monkeypatch.setattr(control, "get_version", lambda: "6.87.5")

    payload = control._managed_update_payload(fetch=False, include_tags=False)

    assert payload["latest_version"] == "6.87.5"
    assert seen == [(["git", "show", f"{LATEST}:VERSION"], True)]


def test_failed_remote_check_is_typed_not_reported_as_current(monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path)
    monkeypatch.setattr(git_ops, "ensure_official_update_remote", lambda *, git_deadline=None: (True, ""))
    monkeypatch.setattr(git_ops, "git_fetch_bounded", lambda _remote, **_kw: (124, "", "timed out"))

    status = git_ops.compute_managed_update_status(fetch=True)

    assert status["check_ok"] is False
    assert status["available"] is False
    assert any(item.startswith("fetch_error:") for item in status["warnings"])
    reads = []
    monkeypatch.setattr(git_ops, "list_official_update_tags", lambda: reads.append(1) or [])
    payload = control._managed_update_payload(fetch=True, include_tags=True)
    assert payload["check_ok"] is False and "official_tags" not in payload and reads == []


@pytest.mark.parametrize("tags", [None, [], [{"tag": "v6.87.5"}]])
def test_only_a_read_official_release_list_is_projected(monkeypatch, tags):
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: {"check_ok": True})
    monkeypatch.setattr(git_ops, "list_official_update_tags", lambda: tags)
    from ouroboros import update_letter
    monkeypatch.setattr(update_letter, "refresh_after_check", lambda *args, **kwargs: None)
    payload = control._managed_update_payload(fetch=True, include_tags=True)
    assert ("official_tags" in payload) is (tags is not None)
    assert payload.get("official_tags") == tags


def test_passive_status_exposes_cache_checked_at_without_from_cache(monkeypatch, tmp_path):
    """R9/R8 truthfulness: a passive read carries the last real check's
    timestamp even when the cached target is consumed, and the timestamp alone
    never claims cached AVAILABILITY (`from_cache` keeps its narrow meaning)."""
    _wire(monkeypatch, tmp_path, ancestor=True)  # consumed target: overlay must not fire
    state = git_ops.compute_managed_update_status(fetch=False)
    assert state["checked_at"] == "2026-08-03T00:00:00Z"
    assert state["checked_target_sha"] == LATEST
    assert not state.get("from_cache")
    assert not state.get("available")


def test_status_exposes_official_repo_url_from_remote(monkeypatch, tmp_path):
    _wire(monkeypatch, tmp_path)
    state = git_ops.compute_managed_update_status(fetch=False)
    assert state["official_repo_url"] == "https://github.com/razzant/ouroboros"


def test_payload_carries_minimal_update_tx_projection(monkeypatch, tmp_path):
    """A re-opened panel can see an active assisted resolution instead of
    reading as ordinary state while a second apply would 409."""
    import supervisor.update_merge as update_merge

    _wire(monkeypatch, tmp_path)
    monkeypatch.setattr(control, "get_version", lambda: "6.87.5")
    monkeypatch.setattr(git_ops, "list_official_update_tags", lambda: [])
    monkeypatch.setattr(
        update_merge, "active_update_tx",
        lambda: {"phase": "assisted_running", "task_id": "task-77"},
    )
    payload = control._managed_update_payload(fetch=False, include_tags=False)
    assert payload["update_tx"] == {
        "active": True, "phase": "assisted_running",
        "task_id": "task-77", "restart_required": False,
    }
    monkeypatch.setattr(
        update_merge, "active_update_tx",
        lambda: {"phase": "rolling_back", "attempt_id": "attempt-9"},
    )
    payload = control._managed_update_payload(fetch=False, include_tags=False)
    assert payload["update_tx"]["attempt_id"] == "attempt-9"  # what update_progress.tx_attempt_id binds to
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    payload = control._managed_update_payload(fetch=False, include_tags=False)
    assert payload["update_tx"] == {"active": False}


def test_list_versions_emits_peeled_commit_sha(monkeypatch):
    """Annotated tags peel %(*objectname) to the COMMIT (never the tag object),
    lightweight tags fall back to %(objectname), and a tab-bearing subject
    survives the maxsplit (wave-2 review finding: the restore-list merge joins
    tags to commits by this sha)."""
    raw = (
        "v2.0.0\t2026-08-30T13:14:00+00:00\t" + "t" * 40 + "\t" + "c" * 40 + "\trelease\twith tab\n"
        + "light\t2026-08-29T10:00:00+00:00\t" + "d" * 40 + "\t\tplain subject\n"
    )
    from supervisor import update_source

    monkeypatch.setattr(update_source, "capture_ref_output", lambda cmd: (0, raw, ""))
    rows = git_ops.list_versions()
    assert rows[0]["sha"] == "c" * 40  # peeled commit, not the tag object
    assert rows[0]["message"] == "release\twith tab"
    assert rows[1]["sha"] == "d" * 40  # lightweight tag: objectname IS the commit
    assert rows[1]["tag"] == "light"


def test_failed_divergence_check_mints_no_checked_at(monkeypatch, tmp_path):
    """A check whose rev-list read failed is NOT a completed check: it must not
    stamp checked_at (or clobber the cache), or a later passive read would
    present the failure as a verified up-to-date (wave-2 critical)."""
    _wire(monkeypatch, tmp_path)
    saved = {}
    import supervisor.state as sup_state
    monkeypatch.setattr(sup_state, "update_state_for", lambda *_a, **_kw: saved.setdefault("wrote", True))
    monkeypatch.setattr(git_ops, "ensure_official_update_remote", lambda *, git_deadline=None: (True, ""))
    monkeypatch.setattr(git_ops, "git_fetch_bounded", lambda _remote, **_kw: (0, "", ""))

    def fake_git_capture(cmd):
        if cmd[:3] == ["git", "remote", "get-url"]:
            return 0, "https://github.com/razzant/ouroboros", ""
        if cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return 0, "ouroboros", ""
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, CURRENT, ""
        if cmd == ["git", "--no-optional-locks", "status", "--porcelain"]:
            return 0, "", ""
        if cmd[:2] == ["git", "log"]:
            return 0, "msg", ""
        if cmd[:4] == ["git", "rev-list", "--left-right", "--count"]:
            return 1, "", "boom"
        return 1, "", "unexpected"

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)
    state = git_ops.compute_managed_update_status(fetch=True)
    assert state["check_ok"] is False
    assert "checked_at" not in state
    assert "divergence_error:boom" in state["warnings"]
    assert "wrote" not in saved  # the last good cache is not clobbered


def test_official_repo_url_strips_credentials():
    assert git_ops._public_repo_url("https://user:tok@github.com/razzant/ouroboros") == "https://github.com/razzant/ouroboros"
    assert git_ops._public_repo_url("https://x-access-token:abc@github.com/o/r.git") == "https://github.com/o/r.git"
    assert git_ops._public_repo_url("git@github.com:razzant/ouroboros.git") == "github.com:razzant/ouroboros.git"
    assert git_ops._public_repo_url("https://github.com/razzant/ouroboros") == "https://github.com/razzant/ouroboros"


def test_passive_overlay_recomputes_availability_after_head_rollback(monkeypatch, tmp_path):
    """A cached "current" verdict must not certify a HEAD that later moved
    below the checked official tip: availability is recomputed against the
    cached sha on every passive read (final-review finding, 2026-08-31)."""
    _wire(monkeypatch, tmp_path)
    base_state = git_ops.load_state()
    base_state["managed_update_cache"].update({"available": False, "behind": 0, "safe_to_apply": False})
    monkeypatch.setattr(git_ops, "load_state", lambda: base_state)
    state = git_ops.compute_managed_update_status(fetch=False)
    assert state["available"] is True
    assert state["from_cache"] is True
    assert state["latest_sha"] == LATEST
    assert state["behind"] == 1


def test_passive_read_hides_checked_at_when_cached_tip_is_unresolvable(monkeypatch, tmp_path):
    """A timestamp over a cached tip that no longer resolves locally would let
    the panel claim "up to date, checked N ago" over a check whose availability
    cannot be validated any more (final-review finding, 2026-08-31)."""
    _wire(monkeypatch, tmp_path)
    real = git_ops.git_capture

    def broken_divergence(cmd):
        if cmd[:4] == ["git", "rev-list", "--left-right", "--count"]:
            return 128, "", "bad revision"
        return real(cmd)

    monkeypatch.setattr(git_ops, "git_capture", broken_divergence)
    state = git_ops.compute_managed_update_status(fetch=False)
    assert "checked_at" not in state
    assert not state.get("available")
    assert any(w.startswith("status_error:") for w in state["warnings"])


def test_passive_payload_projects_letter_without_writing_it(monkeypatch, tmp_path):
    import ouroboros.update_letter as update_letter

    _wire(monkeypatch, tmp_path)
    monkeypatch.setattr(
        update_letter, "refresh_after_check",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("a passive read must not write the letter")),
    )
    monkeypatch.setattr(update_letter, "read_record", lambda drive_root=None, *, strict=False: {
        "key": {"base_sha": CURRENT, "target_sha": LATEST, "update_channel": "stable",
                "target_ref": "refs/ouroboros-managed/tags/v6.87.5"},
        "checked_head_sha": CURRENT, "state": "ready", "text": "one paragraph",
        "author_version": "6.87.4", "target_version": "6.87.5", "written_at": "2026-08-03T00:00:00Z",
        "attempt_id": "att", "error_kind": "", "error_text": "", "last_good": None,
    })

    payload = control._managed_update_payload(fetch=False, include_tags=False)

    assert payload["latest_version"] == "6.87.5"
    assert payload["letter"]["relation"] == "pending"
    assert payload["letter"]["text"] == "one paragraph"
    assert payload["letter"]["author_version"] == "6.87.4"


def test_fetching_payload_writes_the_letter_through_the_one_seam(monkeypatch, tmp_path):
    import ouroboros.update_letter as update_letter

    _wire(monkeypatch, tmp_path)
    status = {"check_ok": True, "available": True, "current_sha": CURRENT, "latest_sha": LATEST,
              "update_channel": "stable", "target_ref": "refs/ouroboros-managed/tags/v6.87.5"}
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: dict(status, fetched=fetch))
    calls = []
    monkeypatch.setattr(update_letter, "refresh_after_check", lambda st, **k: calls.append(st))
    monkeypatch.setattr(update_letter, "read_record", lambda drive_root=None, *, strict=False: None)

    payload = control._managed_update_payload(fetch=True, include_tags=False)

    assert calls and calls[0]["fetched"] is True
    assert payload["letter"] is None and payload["latest_version"] == "6.87.5"


@pytest.mark.parametrize(("facts", "fetch"), [
    pytest.param({}, False, id='facts0-False'),  # unchecked/consumed: absence is not an invented "no local changes"
    pytest.param({"local_changes": "absent", "local_changes_base": CURRENT}, True, id='facts1-True'),
    pytest.param({"local_changes": "present", "local_changes_base": CURRENT}, False, id='facts2-False'),
    pytest.param({"local_changes": "unknown", "local_changes_base": "", "local_changes_reason": "several_bases"}, True, id='facts3-True'),
])
def test_gateway_preserves_optional_local_content_facts(monkeypatch, tmp_path, fetch, facts):
    import ouroboros.update_letter as update_letter

    _wire(monkeypatch, tmp_path)
    status = {"current_sha": CURRENT, "latest_sha": LATEST, **facts}
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: dict(status))
    monkeypatch.setattr(update_letter, "refresh_after_check", lambda *_a, **_k: None)
    monkeypatch.setattr(update_letter, "read_record", lambda drive_root=None, *, strict=False: None)
    payload = control._managed_update_payload(fetch=fetch, include_tags=False)
    assert {key: value for key, value in payload.items() if key.startswith("local_changes")} == facts


def test_pending_local_work_is_projected_without_exposing_raw_transaction(monkeypatch, tmp_path):
    import supervisor.update_merge as update_merge
    _wire(monkeypatch, tmp_path)
    tx = {"phase": "pending_boot_smoke", "stash_restore": {"status": "applying", "stash_sha": "s" * 40}}
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: tx)
    payload = control._managed_update_payload(fetch=False, include_tags=False)
    assert payload["update_tx"]["local_work_recovery"] is True
    assert "stash_restore" not in payload["update_tx"]
    tx.pop("stash_restore")
    assert "local_work_recovery" not in control._managed_update_payload(fetch=False, include_tags=False)["update_tx"]
    tx.update(phase="marker_cleanup_retry", gate_blocked_reason="rollback_restart_pending")
    assert control._managed_update_payload(fetch=False, include_tags=False)["update_tx"]["local_work_recovery"] is True


def test_assisted_recovery_status_projects_only_the_active_hold(monkeypatch, tmp_path):
    from supervisor import update_merge

    _wire(monkeypatch, tmp_path)
    tx = {"phase": "assisted_resolution", "attempt_id": "waiting", "assisted_recovery_hold": "git_unverified",
          "git_failure": {"stderr": "private checkout diagnostics"}}
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: tx)
    read = lambda: control._managed_update_payload(fetch=False, include_tags=False)["update_tx"]
    assert read()["assisted_recovery_held"] is True
    assert read()["attempt_id"] == "waiting"
    assert "private checkout diagnostics" not in str(read()) and "assisted_recovery_hold" not in read()
    tx["_schema_version"] = update_merge.UPDATE_TX_SCHEMA_VERSION + 1
    assert "assisted_recovery_held" not in read()
    tx.clear()
    tx.update(phase="assisted_resolution", attempt_id="next")
    assert "assisted_recovery_held" not in read()
