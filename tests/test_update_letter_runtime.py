"""The Runtime context carries the update letter with its qualification in counts; the whole record has a reader."""
from __future__ import annotations

import json

from ouroboros import store_import, update_letter
from ouroboros.tools.query_data import _query_data
from ouroboros.tools.registry import ToolContext

BASE, TARGET = "a" * 40, "b" * 40


def _retained_record(root, *, target, channel="stable", ref="managed/main"):
    """A letterless record whose check retained exactly one range: its offered keys and its
    material pointer all name that range, as a real Check-and-record leaves them."""
    key = {"base_sha": BASE, "target_sha": target, "update_channel": channel, "target_ref": ref}
    record = {"schema": 1, "state": "none", "text": "", "last_good": None, "key": dict(key),
              "checked_key": dict(key),
              "material": {"key": dict(key), "collected_at": "2026-12-10T09:00:00Z", "text_bytes": 152000,
                           "commits": 17, "bodies_read": 17, "bodies_omitted": 0}}
    path = root / "state" / "update_letter.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


def _cache_state(*, latest, channel="stable", ref="managed/main", head=BASE):
    return {"managed_update_cache": {"latest_sha": latest, "available": True, "behind": 3,
                                     "checked_at": "2026-12-10T09:05:00Z", "update_channel": channel,
                                     "target_ref": ref, "checked_head_sha": head}}


def _after_a_check(root, *, feed, checkout=BASE):
    """The record as a successful Check leaves it when the same range was already retained: ``_with_check_facts``
    writes the check's own key (the shape ``_key_from_status`` builds from the running baseline and the
    checked feed) exactly as ``_record_check`` hands it over, and keeps the material under its earlier key."""
    path = root / "state" / "update_letter.json"
    key = {"base_sha": BASE, "target_sha": TARGET, **feed}
    record = update_letter._with_check_facts(json.loads(path.read_text(encoding="utf-8")), key, {},
                                            running_sha=BASE, checkout_sha=checkout, target_version="7.14.0")
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


def _writer_outcome(root, base, target):
    """The real save gate, as ``record_update_description`` calls it; Git answers only the target's version."""
    def git(argv):
        return (0, "7.14.0", "") if argv[:2] == ["git", "show"] else (1, "", "")

    return update_letter.save_description("What the range brings.", base, target, 0,
                                          author={"task_id": "runtime-writer", "model": "m"},
                                          drive_root=root, git=git)["outcome"]


CHECKS = [{"name": "full_battery", "status": "passed", "source": "author_declared", "detail": "x" * 400},
          {"name": "cost_contract", "status": "unknown", "source": "missing", "detail": "No execution evidence."}]


def _record(root):
    commits = [{"sha": f"{n:040x}", "subject": f"commit {n} " + "s" * 200, "date": "2026-10-27T10:00:00+00:00",
                "receipt": {"schema": 1, "checks": CHECKS, "review": {"observed": "pass", "declared": "pass"}}
                if n % 2 else None, "body_read": True} for n in range(40)]
    github = {"status": "partial", "reason": "GitHub response page budget reached.", "missing_shas": ["c" * 40],
              "runs": [{"sha": commits[0]["sha"], "status": "completed", "conclusion": "success"},
                       {"sha": commits[1]["sha"], "status": "completed", "conclusion": "failure"},
                       {"sha": commits[2]["sha"], "status": "in_progress", "conclusion": None}]}
    qualification = {"base_sha": BASE, "target_sha": TARGET, "commits": commits, "github": github}
    record = {"state": "ready", "text": "WHAT THIS UPDATE BRINGS", "key": {"base_sha": BASE, "target_sha": TARGET},
              "author_version": "7.8.0", "target_version": "7.9.0", "written_at": "2026-10-27T10:00:00+00:00",
              "qualification": qualification, "checked_head_sha": BASE}
    path = root / "state" / "update_letter.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


def test_the_runtime_letter_keeps_its_text_and_summarizes_the_qualification(tmp_path):
    record = _record(tmp_path)
    state = {"managed_update_cache": {"latest_sha": TARGET, "available": True, "checked_at": "2026-10-27T10:05:00Z",
                                      "checked_head_sha": BASE}}
    fact = update_letter.official_update_projection(BASE, drive_root=tmp_path, state=state)
    letter = fact["letter"]
    assert fact["status"] == "update_available" and letter["text"] == "WHAT THIS UPDATE BRINGS"
    assert letter["relation"] == "pending" and letter["target_version"] == "7.9.0"
    assert letter["qualification"] == {
        "base_sha": BASE, "target_sha": TARGET, "commits": 40, "with_receipt": 20,
        "checks": {"full_battery": {"passed (author_declared)": 20}, "cost_contract": {"unknown (missing)": 20}},
        "reviews": [{"observed": "pass", "state": "not_recorded", "relation": "not_recorded", "declared": "pass",
                     "count": 20}],
        "post_merge": {"read": "partial", "reason": "GitHub response page budget reached.",
                       "runs": {"success": 1, "failure": 1, "in_progress": 1}, "missing": 1},
        "full": "query_data(op='json', kind='update_letter')"}
    assert len(json.dumps(letter)) * 10 < len(json.dumps(record["qualification"]))
    # The panel and the letter's author read the record itself, untouched.
    panel = update_letter.project_letter(update_letter.read_record(tmp_path), head_sha=BASE, latest_sha=TARGET)
    assert panel["qualification"] == record["qualification"]
    assert json.loads((tmp_path / "state" / "update_letter.json").read_text(encoding="utf-8")) == record


def test_a_letterless_record_brings_only_the_applied_update_s_material_pointer(tmp_path):
    """After apply a level check names no range. A record that never held a description still names the material it
    retained, so the Runtime carries the same small pointer the panel's Write uses: no text, no material body, and
    no description sources while nothing is on offer."""
    material = {"key": {"base_sha": BASE, "target_sha": TARGET, "update_channel": "stable", "target_ref": "managed/main"},
                "collected_at": "2026-11-17T08:00:00Z", "text_bytes": 152000, "commits": 17, "bodies_read": 17,
                "bodies_omitted": 0}
    level = {"base_sha": TARGET, "target_sha": TARGET, "update_channel": "stable", "target_ref": "managed/main"}
    path = tmp_path / "state" / "update_letter.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": 1, "state": "none", "text": "", "last_good": None, "key": level,
                                "checked_key": level, "material": material}), encoding="utf-8")
    state = {"managed_update_cache": {"latest_sha": TARGET, "available": False, "checked_at": "2026-11-17T08:05:00Z",
                                      "checked_head_sha": TARGET}}
    fact = update_letter.official_update_projection(TARGET, drive_root=tmp_path, state=state)
    letter = fact["letter"]
    assert fact["status"] == "up_to_date" and "description_sources" not in fact
    assert (letter["state"], letter["text"], letter["key"], letter["checked_key"]) == ("none", "", {}, None)
    assert letter["material"] == material, "the pointer, never the material's text"


def test_a_letter_without_qualification_is_unchanged(tmp_path):
    from ouroboros.update_qualification import runtime_letter

    assert runtime_letter(None) is None and runtime_letter({"text": "t"}) == {"text": "t"}
    assert runtime_letter({"text": "t", "qualification": None}) == {"text": "t", "qualification": None}


def test_query_data_reads_saved_legacy_coverage_as_the_updates_panel_does(tmp_path):
    """The letter's author follows CHECK_FACTS to query_data: coverage saved before CI published measured bases is
    gone there as on the panel, the record on disk is untouched, and the reshaped bytes say they are reconstructed."""
    store_import.ensure_current_store(tmp_path, with_children=False)
    record = _record(tmp_path)
    commits = record["qualification"]["commits"]
    record["qualification"]["github"].update(missing_shas=[], absent_shas=[commits[3]["sha"]])
    record["qualification"]["github"]["runs"][1]["covered_shas"] = [commits[3]["sha"]]  # no measured base
    path = tmp_path / "state" / "update_letter.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="caller")
    result = json.loads(_query_data(ctx, op="json", kind="update_letter", select="qualification.github",
                                    max_bytes=1_000_000))
    panel = update_letter.read_record(tmp_path)["qualification"]["github"]
    assert result["status"] == "ok" and result["data"] == panel and result["reconstructed"] is True
    assert commits[3]["sha"] in panel["missing_shas"] and not any(run.get("covered_shas") for run in panel["runs"])
    assert json.loads(path.read_text(encoding="utf-8")) == record


def test_query_data_reads_the_whole_letter_from_the_installation_root(tmp_path):
    store_import.ensure_current_store(tmp_path, with_children=False)
    record = _record(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="caller")
    result = json.loads(_query_data(ctx, op="json", kind="update_letter", max_bytes=1_000_000))
    assert result["status"] == "ok" and result["data"] == record and result["source"]["plane"] == "canonical"
    refused = json.loads(_query_data(ctx, op="json", kind="update_letter", child_task_id="second"))
    assert refused["status"] == "error" and "installation-wide" in refused["message"]


def test_description_sources_come_only_with_the_retained_range_that_is_the_offer(tmp_path, monkeypatch):
    """Valid A: the cache's offer is exactly the range the record's check retained — a key
    the save gate would accept and the material it points at — so the Runtime fact points
    the writer at the sources."""
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "stable")
    _retained_record(tmp_path, target=TARGET)
    fact = update_letter.official_update_projection(BASE, drive_root=tmp_path, state=_cache_state(latest=TARGET))
    assert fact["status"] == "update_available"
    assert fact["description_sources"] == update_letter.DESCRIPTION_SOURCES
    assert "description_needs_check" not in fact


def test_a_probe_found_update_keeps_visibility_but_needs_a_check_before_describing(tmp_path, monkeypatch):
    """Pending B over A: the six-hour probe moved the offer to B while the record still
    retains A. A writer sent to describe B would be refused (range_not_offered), so the
    fact says plainly that the owner's explicit Check must record B first; B stays visible."""
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "stable")
    _retained_record(tmp_path, target=TARGET)
    fact = update_letter.official_update_projection(BASE, drive_root=tmp_path,
                                                    state=_cache_state(latest="c" * 40))
    assert fact["status"] == "update_available" and fact["target"]["sha"] == "c" * 40
    assert "description_sources" not in fact
    assert fact["description_needs_check"] == update_letter.DESCRIPTION_NEEDS_CHECK


def test_an_offer_without_any_retained_record_needs_a_check_before_describing(tmp_path, monkeypatch):
    """Entirely absent: the probe alone set the offer and no record exists. The
    availability stands, the letter is nothing, and the description fact stays a plain
    needs-check statement without gathering or writing anything."""
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "stable")
    fact = update_letter.official_update_projection(BASE, drive_root=tmp_path,
                                                    state=_cache_state(latest=TARGET))
    assert fact["status"] == "update_available" and fact["letter"] is None
    assert fact["description_needs_check"] == update_letter.DESCRIPTION_NEEDS_CHECK
    assert "description_sources" not in fact
    assert not (tmp_path / "state" / "update_letter.json").exists(), "the passive read gathered nothing"


def test_the_same_shas_through_another_feed_do_not_take_the_write_instruction(tmp_path, monkeypatch):
    """Wrong channel, then wrong ref: the record retained this very range through Stable's
    tag feed while the offer names the same SHAs through Development's branch — the target
    label alone does not make the retained range the offered update."""
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "development")
    _retained_record(tmp_path, target=TARGET, channel="stable", ref="managed/tags/v7.14.0")
    fact = update_letter.official_update_projection(
        BASE, drive_root=tmp_path, state=_cache_state(latest=TARGET, channel="development",
                                                     ref="origin/ouroboros"))
    assert fact["status"] == "update_available"
    assert "description_sources" not in fact
    assert fact["description_needs_check"] == update_letter.DESCRIPTION_NEEDS_CHECK
    _retained_record(tmp_path, target=TARGET, channel="development", ref="managed/tags/v7.14.0")
    fact = update_letter.official_update_projection(
        BASE, drive_root=tmp_path, state=_cache_state(latest=TARGET, channel="development",
                                                     ref="origin/ouroboros"))
    assert fact["description_needs_check"] == update_letter.DESCRIPTION_NEEDS_CHECK


def test_a_check_after_a_channel_switch_offers_the_commits_the_material_keeps_under_the_earlier_feed(
        tmp_path, monkeypatch):
    """QA to Development on identical commits. The material stays under its QA key, the owner's explicit
    Check on Development rewrites only the check's own key, and the save gate accepts the range by its SHAs:
    the Runtime fact must agree with the writer it points to."""
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "development")
    offer = _cache_state(latest=TARGET, channel="development", ref="origin/ouroboros")
    _retained_record(tmp_path, target=TARGET, channel="qa", ref="managed/tags/v7.14.0-rc1")
    # Before the owner's Check the record has examined this range through QA's feed only.
    before = update_letter.official_update_projection(BASE, drive_root=tmp_path, state=offer)
    assert "description_sources" not in before and before["description_needs_check"]
    record = _after_a_check(tmp_path, feed={"update_channel": "development", "target_ref": "origin/ouroboros"})
    assert record["material"]["key"]["update_channel"] == "qa"
    assert record["checked_key"]["update_channel"] == "development"
    fact = update_letter.official_update_projection(BASE, drive_root=tmp_path, state=offer)
    assert fact["status"] == "update_available"
    assert fact["description_sources"] == update_letter.DESCRIPTION_SOURCES
    assert "description_needs_check" not in fact
    assert _writer_outcome(tmp_path, BASE, TARGET) == "saved"


def test_the_writable_range_starts_at_the_running_server_not_at_the_checked_out_head(tmp_path, monkeypatch):
    """The checkout moved while the server still runs its start: the cache's counts describe the new HEAD, the
    check's key and the material start at the running baseline. The writer accepts running..target and refuses
    checkout..target; the fact follows the writer. A probe-only target still needs a check."""
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "stable")
    checkout = "d" * 40
    _retained_record(tmp_path, target=TARGET)
    _after_a_check(tmp_path, feed={"update_channel": "stable", "target_ref": "managed/main"}, checkout=checkout)
    fact = update_letter.official_update_projection(
        checkout, drive_root=tmp_path, state=_cache_state(latest=TARGET, head=checkout))
    assert fact["status"] == "update_available" and fact["checked_head"] == checkout
    assert fact["description_sources"] == update_letter.DESCRIPTION_SOURCES
    assert _writer_outcome(tmp_path, checkout, TARGET) == "range_not_offered"
    assert _writer_outcome(tmp_path, BASE, TARGET) == "saved"
    probe_only = update_letter.official_update_projection(
        checkout, drive_root=tmp_path, state=_cache_state(latest="c" * 40, head=checkout))
    assert probe_only["status"] == "update_available" and probe_only["target"]["sha"] == "c" * 40
    assert "description_sources" not in probe_only
    assert probe_only["description_needs_check"] == update_letter.DESCRIPTION_NEEDS_CHECK
