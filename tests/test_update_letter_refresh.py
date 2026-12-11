"""Running-generation ranges, same-range reuse, and the origin of a shown text versus a failed read."""
import json
import pathlib
import subprocess

import pytest

from ouroboros import server_process, update_letter as ul
from tests.test_update_letter import _capture_for, _commit, _git, _record, _status, history_repo  # noqa: F401

REPO = pathlib.Path(__file__).resolve().parents[1]



def test_server_baseline_is_captured_once_even_when_initial_identity_is_unknown(tmp_path, monkeypatch):
    from ouroboros.gateway import state

    monkeypatch.setattr(server_process, "_source_baseline", None)
    monkeypatch.setattr(state, "_git_checkout_identity", lambda repo: ("branch", "a" * 40))
    assert server_process.capture_server_source_baseline(tmp_path) == "a" * 40
    monkeypatch.setattr(state, "_git_checkout_identity", lambda repo: ("branch", "b" * 40))
    assert server_process.capture_server_source_baseline(tmp_path) == "a" * 40
    monkeypatch.setattr(server_process, "_source_baseline", None)
    monkeypatch.setattr(state, "_git_checkout_identity", lambda repo: (None, ""))
    assert server_process.capture_server_source_baseline(tmp_path) == ""
    monkeypatch.setattr(state, "_git_checkout_identity", lambda repo: ("branch", "b" * 40))
    assert server_process.capture_server_source_baseline(tmp_path) == ""


def test_runtime_status_preserves_checkout_and_only_reads_captured_baseline(monkeypatch):
    monkeypatch.setattr(server_process, "_source_baseline", "a" * 40)
    status = _status(current_sha="b" * 40, latest_sha="", checked_target_sha="c" * 40, available=False)
    bound = ul.runtime_status(status)
    assert bound["current_sha"] == "b" * 40 and bound["running_sha"] == "a" * 40
    assert bound["available"] is False and bound["latest_sha"] == ""
    assert "running_sha" not in status
    assert ul._key_from_status(bound)["target_sha"] == "c" * 40


def _stored_material(drive, key):
    (drive / "state").mkdir(parents=True, exist_ok=True)
    ul.atomic_write_json(ul.material_path(drive), {"schema": 1, "key": key, "text": "commits", "text_bytes": 7})


def test_same_range_reuses_its_material_and_never_touches_the_text(tmp_path, monkeypatch):
    from ouroboros.update_qualification import range_qualification
    record = _record(revision=2)
    record["qualification"] = range_qualification({"base_sha": "a" * 40, "target_sha": "b" * 40,
        "commits": [{"sha": "b" * 40, "subject": "change", "body": ""}]}, "")
    ul.atomic_write_json(ul.record_path(tmp_path), record)
    _stored_material(tmp_path, record["key"])
    monkeypatch.setattr(ul, "_default_git", lambda: lambda cmd: (1, "", ""))
    calls = []
    monkeypatch.setattr(ul, "collect_range_material", lambda *a, **k: calls.append(a))
    for _ in range(2):
        checked = ul.refresh_after_check(_status(), drive_root=tmp_path)
        assert (checked["text"], checked["revision"]) == (record["text"], 2)
    assert calls == []
    # An old record whose last attempt failed keeps its shown text through every check.
    failed = _record(key={**record["key"], "target_sha": "c" * 40}, state="failed", text="", last_good=record,
                     qualification=record["qualification"])
    ul.atomic_write_json(ul.record_path(tmp_path), failed)
    assert ul.refresh_after_check(_status(), drive_root=tmp_path)["last_good"]["text"] == record["text"]
    assert calls == []


def test_running_baseline_collects_cumulative_commits_despite_disk_advance(history_repo, tmp_path, monkeypatch):  # noqa: F811
    repo, base = history_repo["repo"], history_repo["base"]
    middle, target = history_repo["c1"], history_repo["c4"]
    monkeypatch.setattr(ul, "_default_git", lambda: _capture_for(repo))
    collect = ul.collect_range_material
    calls = []
    monkeypatch.setattr(ul, "collect_range_material", lambda b, t, **k: calls.append(collect(b, t, **k)) or calls[-1])
    drive = tmp_path / "drive"
    status = _status(current_sha=middle, running_sha=base, latest_sha=target)
    first = ul.refresh_after_check(status, drive_root=drive)
    assert first["checked_key"]["base_sha"] == base and first["state"] == "none"
    assert {r["sha"] for r in calls[0]["commits"]} == set(_git(repo, "rev-list", f"{base}..{target}").splitlines())
    saved = ul.save_description("Cumulative description", base, target, 0, author={"task_id": "t", "model": "m"},
                                drive_root=drive, git=_capture_for(repo))
    assert saved["outcome"] == "saved"
    # Disk consumed the target; the running generation did not. Reuse A→C.
    landed = dict(status, current_sha=target, latest_sha="", checked_target_sha=target, available=False)
    ul.refresh_after_check(landed, drive_root=drive)
    assert len(calls) == 1
    panel = ul.project_letter_for_panel(landed, drive_root=drive)
    assert panel["relation"] == "pending" and panel["description_current"] is True
    context = ul.official_update_projection(target, drive_root=drive, state={"managed_update_cache": {
        "latest_sha": target, "available": False, "checked_at": "now"}})
    assert context["status"] == "up_to_date" and context["letter"]["relation"] == "applied"
    # Same target, new running generation: B→C, not A→C.
    ul.refresh_after_check(dict(status, running_sha=middle), drive_root=drive)
    assert len(calls) == 2 and calls[-1]["base_sha"] == middle
    # Target advances again: always the full baseline→target range.
    (repo / "new.txt").write_text("new", encoding="utf-8")
    newest = _commit(repo, "new target")
    ul.refresh_after_check(dict(status, latest_sha=newest), drive_root=drive)
    assert calls[-1]["base_sha"] == base and calls[-1]["target_sha"] == newest
    assert middle in {r["sha"] for r in calls[-1]["commits"]}
    material = json.loads(ul.material_path(drive).read_text(encoding="utf-8"))
    assert material["key"]["target_sha"] == newest and f"- {middle} " in material["text"]
    request = ul.author_request_text(ul.read_record(drive), {
        "mode": "write", "key": ul.read_record(drive)["checked_key"], "revision_at_request": 1})
    assert f"{base}..{newest}" in request and "expected_revision=1" in request
    # The saved text keeps its own range while the newer target waits for its own description.
    assert ul.read_record(drive)["key"]["target_sha"] == target


def test_an_unreadable_new_range_keeps_shown_origin_and_names_its_own(tmp_path, monkeypatch):
    good = _record()
    ul.atomic_write_json(ul.record_path(tmp_path), good)
    status = _status(current_sha="b" * 40, running_sha="b" * 40, latest_sha="c" * 40)
    monkeypatch.setattr(ul, "collect_range_material",
                        lambda *a, **k: (_ for _ in ()).throw(ul.MaterialUnavailable("git log failed (rc=128)")))
    monkeypatch.setattr(ul, "_default_git", lambda: lambda cmd: (1, "", ""))
    ul.refresh_after_check(status, drive_root=tmp_path)
    view = ul.project_letter_for_panel(status, drive_root=tmp_path)
    assert view["relation"] == "applied" and view["state"] == "ready"
    assert view["key"] == good["key"] and view["text"] == good["text"]
    assert view["written_at"] == good["written_at"] and view["failed_at"]
    assert view["latest_failed_key"] == ul._key_from_status(status) and view["error_kind"] == "material_unavailable"
    assert view["description_current"] is False


def test_unknown_baseline_never_uses_disk_head_or_reads_a_range(tmp_path, monkeypatch):
    good = _record()
    ul.atomic_write_json(ul.record_path(tmp_path), good)
    calls = []
    monkeypatch.setattr(ul, "collect_range_material", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(ul, "_default_git", lambda: lambda cmd: (1, "", ""))
    record = ul.refresh_after_check(_status(running_sha=""), drive_root=tmp_path)
    assert record["material_error"]["kind"] == "runtime_source_unavailable" and calls == []
    assert record["text"] == good["text"] and record["key"] == good["key"]
    assert json.loads(ul.record_path(tmp_path).read_text(encoding="utf-8"))["checked_key"]["base_sha"] == ""


def _panel_reads(data):
    """The real panel projector reading the producer's serialized status, as the page receives it."""
    script = ("import fs from 'node:fs'; import { updateLetterView } from './web/modules/update_letter_view.js';"
              "import { updateVerdict } from './web/modules/updates.js';"
              "const data = JSON.parse(fs.readFileSync(0, 'utf8'));"
              "const view = updateLetterView(data, '', {}, updateVerdict(data, ''));"
              "console.log(JSON.stringify({ markdown: view.markdown, label: view.label, note: view.note,"
              " action: view.action?.label ?? null }));")
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", script], cwd=REPO, check=True,
                                     capture_output=True, text=True, encoding="utf-8", input=json.dumps(data)).stdout)


def _earlier_and_offered(repo, base, shape):
    """C was offered first, D is offered now: D on C's line, D merging C's side branch, or D rewritten without C."""
    if shape == "first_parent":
        (repo / "earlier.txt").write_text("c\n", encoding="utf-8")
        earlier = _commit(repo, "the earlier offer")
        (repo / "grown.txt").write_text("d\n", encoding="utf-8")
        return earlier, _commit(repo, "grown since")
    _git(repo, "checkout", "-q", "-b", "side", base)
    (repo / "earlier.txt").write_text("c\n", encoding="utf-8")
    earlier = _commit(repo, "the earlier offer")
    _git(repo, "checkout", "-q", "main")
    (repo / "main.txt").write_text("m\n", encoding="utf-8")
    _commit(repo, "main work")
    if shape == "merged_side":
        _git(repo, "merge", "-q", "--no-ff", "-m", "merge the earlier offer", earlier)
    return earlier, _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize(("shape", "channel", "earlier_ref", "offered_ref"), [
    ("merged_side", "stable", "refs/ouroboros-managed/tags/v1.5.0", "refs/ouroboros-managed/tags/v1.6.0"),
    ("first_parent", "development", "origin/ouroboros", "origin/ouroboros"),
    ("rewritten", "development", "origin/ouroboros", "origin/ouroboros")])
def test_the_check_judges_an_earlier_target_in_the_whole_range_and_the_panel_reads_it(
        history_repo, tmp_path, monkeypatch, shape, channel, earlier_ref, offered_ref):  # noqa: F811
    """A writer was asked for base..C and the branch moved on to D. The check of D judges C against every commit it
    collected (a merged side branch and commits past the body bound included), the writer's save of C lands after
    that check, and the panel reads the judgement from the serialized status. A rewritten D does not hold C."""
    from ouroboros.task_results import write_task_result

    repo, base = history_repo["repo"], history_repo["c4"]
    earlier, offered = _earlier_and_offered(repo, base, shape)
    git = _capture_for(repo)
    collect = ul.collect_range_material
    monkeypatch.setattr(ul, "collect_range_material", lambda b, t, **k: collect(b, t, **{**k, "max_bodies": 1}))
    drive = tmp_path / "drive"
    (drive / "state").mkdir(parents=True)
    request = {"task_id": "writer-c", "mode": "write", "requested_at": "2026-12-01T10:00:00+00:00",
               "revision_at_request": 0, "key": {"base_sha": base, "target_sha": earlier,
                                                 "update_channel": channel, "target_ref": earlier_ref}}
    ul.atomic_write_json(ul.record_path(drive), {"schema": 1, "state": "none", "text": "", "last_good": None,
                                                  "key": request["key"], "checked_key": request["key"], "request": request})
    status = {"check_ok": True, "available": True, "current_sha": base, "running_sha": base, "latest_sha": offered,
              "checked_target_sha": offered, "update_channel": channel, "target_ref": offered_ref}
    ul.refresh_after_check(status, drive_root=drive, git=git)
    record = ul.read_record(drive)
    inside = shape != "rewritten"
    assert record["range_witness"] == {"base_sha": base, "target_sha": offered, "inside": {earlier: inside}}
    assert (earlier in {c["sha"] for c in record["qualification"]["commits"]}) == (shape == "first_parent")
    assert record["material"]["bodies_omitted"] >= (1 if shape == "merged_side" else 0)
    # The writer's own save lands after that check; the judgement of its target stands for it.
    assert ul.save_description("What the earlier offer brings.", base, earlier, 0, drive_root=drive, git=git,
                               author={"task_id": "writer-c", "model": "m"})["outcome"] == "saved"
    write_task_result(drive, "writer-c", "completed", result="saved")
    letter = json.loads(json.dumps(ul.project_letter_for_panel(status, drive_root=drive)))
    assert letter["relation"] == "superseded" and letter["target_in_offer"] is inside
    shown = _panel_reads({**status, "managed": True, "safe_to_apply": True, "current_version": "1.4.0",
                          "latest_version": "1.6.0", "letter": letter})
    if inside:
        assert shown == {"markdown": "What the earlier offer brings.", "label": "Earlier update",
                         "action": "Update description",
                         "note": f"This description covers an earlier update ({base[:8]} → {earlier[:8]}); "
                                 "changes found since are not in it."}
    else:
        assert shown == {"markdown": "", "label": "What's new", "action": "Describe this update",
                         "note": "No description of this update yet."}
    # The judgement belongs to that one range: another target or another running base reads none of it.
    record = ul.read_record(drive)
    for head, latest in ((base, "f" * 40), ("e" * 40, offered)):
        assert ul.project_letter(record, head_sha=head, latest_sha=latest)["target_in_offer"] is False


def test_an_exact_negative_membership_witness_does_not_scan_qualification():
    class UnreadableLine(list):
        def __iter__(self):
            raise AssertionError("an exact negative judgement needs no first-parent scan")

    base, earlier, latest = (part * 40 for part in "bcd")
    pins = {"base_sha": base, "target_sha": latest}
    record = {"range_witness": {**pins, "inside": {earlier: False}},
              "qualification": {**pins, "commits": UnreadableLine([{"sha": earlier}])}}
    assert ul._target_in_offer(record, earlier, base, latest) is False
    record["range_witness"]["target_sha"] = "e" * 40
    record["qualification"]["commits"] = [{"sha": earlier}]
    assert ul._target_in_offer(record, earlier, base, latest) is True


def test_a_save_of_the_range_offered_before_lands_while_the_check_reads_git(
        history_repo, tmp_path, monkeypatch):  # noqa: F811
    """No request: the last check offered base..C, and a direct turn saves C while the check of D reads Git. That
    check judged C as well (an offered range a save could still bring), so the saved text names its range at once."""
    repo, base = history_repo["repo"], history_repo["c4"]
    earlier, offered = _earlier_and_offered(repo, base, "merged_side")
    git = _capture_for(repo)
    drive = tmp_path / "drive"
    (drive / "state").mkdir(parents=True)
    key = {"base_sha": base, "target_sha": earlier, "update_channel": "development", "target_ref": "origin/ouroboros"}
    ul.atomic_write_json(ul.record_path(drive), {"schema": 1, "state": "none", "text": "", "last_good": None,
                                                  "key": key, "checked_key": key})
    collect = ul.collect_range_material

    def collect_while_a_turn_saves(b, t, **k):
        saved = ul.save_description("What the earlier offer brings.", base, earlier, 0, drive_root=drive, git=git,
                                    author={"task_id": "turn1", "model": "m"})
        assert saved["outcome"] == "saved"
        return collect(b, t, **k)

    monkeypatch.setattr(ul, "collect_range_material", collect_while_a_turn_saves)
    status = {"check_ok": True, "available": True, "current_sha": base, "running_sha": base, "latest_sha": offered,
              "checked_target_sha": offered, "update_channel": "development", "target_ref": "origin/ouroboros"}
    record = ul.refresh_after_check(status, drive_root=drive, git=git)
    assert record["text"] == "What the earlier offer brings." and record["key"]["target_sha"] == earlier
    assert record["range_witness"] == {"base_sha": base, "target_sha": offered, "inside": {earlier: True}}
    assert ul.project_letter_for_panel(status, drive_root=drive)["target_in_offer"] is True


def test_a_recorded_range_judges_a_text_it_never_judged_without_collecting_again(
        history_repo, tmp_path, monkeypatch):  # noqa: F811
    """A record from before the whole-range judgement gets it from a later check of the same range without that
    range being collected again: once, from Git. An unread answer is not "outside": the text keeps no witness
    until a readable check, and a judged target is not asked again."""
    repo, base, earlier, offered = (history_repo[name] for name in ("repo", "base", "c2", "c4"))
    drive = tmp_path / "drive"
    (drive / "state").mkdir(parents=True)
    key = {"base_sha": base, "target_sha": offered, "update_channel": "stable", "target_ref": "managed/main"}
    ul.atomic_write_json(ul.record_path(drive), _record(
        key={**key, "target_sha": earlier}, text="The earlier text.", revision=1, checked_key=key,
        qualification={"base_sha": base, "target_sha": offered, "commits": []}))
    _stored_material(drive, key)
    monkeypatch.setattr(ul, "collect_range_material", lambda *a, **k: pytest.fail("the recorded range was collected again"))
    status = _status(current_sha=base, running_sha=base, latest_sha=offered, checked_target_sha=offered)
    real = _capture_for(repo)

    def unread(cmd):
        return (128, "", "fatal: unreadable") if cmd[:3] == ["git", "merge-base", "--is-ancestor"] else real(cmd)

    ul.refresh_after_check(status, drive_root=drive, git=unread)
    assert ul.read_record(drive)["range_witness"] == {"base_sha": base, "target_sha": offered, "inside": {}}
    assert ul.project_letter_for_panel(status, drive_root=drive)["target_in_offer"] is False
    ul.refresh_after_check(status, drive_root=drive, git=real)
    assert ul.read_record(drive)["range_witness"]["inside"] == {earlier: True}
    assert ul.project_letter_for_panel(status, drive_root=drive)["target_in_offer"] is True
    calls = []
    ul.refresh_after_check(status, drive_root=drive, git=lambda cmd: calls.append(cmd) or real(cmd))
    assert ["git", "merge-base", "--is-ancestor", earlier, offered] not in calls
    assert ul.read_record(drive)["range_witness"]["inside"] == {earlier: True}
