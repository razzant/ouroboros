"""Shape errors reject manifests; semantic errors drop only their own contribution."""
from __future__ import annotations

import json

import pytest

from ouroboros.contracts.skill_manifest import SkillManifestError, parse_skill_manifest_text
from ouroboros.extension_ui_validation import declares_search, validate_contributions
from ouroboros.tools.skill_preflight import _widget_schema_findings

TEMPLATE = {"id": "simpler", "placement": "composer.plus", "label": "Explain simpler",
            "action": {"verb": "draft.insert", "text": "Explain more simply."}}
STT = {"id": "speech", "provides": "stt", "label": "Speech", "runtime": "server",
       "route": "transcribe", "destination": "host", "formats": ["audio/webm", "audio/mp4"],
       "max_bytes": 393216, "max_seconds": 60}
CHIP = {"id": "quota", "placement": "composer.chips", "label": "Quota",
        "source": {"route": "chip", "refresh_s": 60}, "action": {"verb": "open.tab"}}
SEARCH = {"title": "Finder", "version": 1, "tool": "web_search_provider",  # the top-level web_search_provider block
          "endpoint": {"setting": "FINDER_URL"}, "required_settings": ["FINDER_KEY"]}
CLIENT = {"id": "voice", "provides": "tts", "label": "Voice", "runtime": "client",
          "destination": "device", "render": {"kind": "host", "entry": "ui/voice.js"}}


def manifest(entries, *, kind="instruction", permissions=()):
    return parse_skill_manifest_text(json.dumps({"name": "demo", "type": kind,
        "description": "Test", "version": "1", "permissions": list(permissions), "contributes": entries}))


@pytest.mark.parametrize("bad", [None, [1], [{}], [TEMPLATE, TEMPLATE], [{**TEMPLATE, "provides": "stt"}]])
def test_structural_refusal_teaches_and_valid_neighbor_parses(bad):
    with pytest.raises(SkillManifestError) as error:
        manifest(bad)
    assert error.value.problem and error.value.fix_hint
    parsed = manifest([TEMPLATE])
    assert parsed.contributes == [TEMPLATE]
    assert "contributes" not in parsed.raw_extra


def test_optional_and_maximum_list():
    assert parse_skill_manifest_text('{"name":"demo"}').contributes == []
    assert len(manifest([{**TEMPLATE, "id": str(i)} for i in range(32)]).contributes) == 32


@pytest.mark.parametrize("patch", [
    {"placement": "sidebar"}, {"order": True}, {"render": {"kind": "iframe"}},
    {"render": {"kind": "declarative", "entry": "ui/x.js"}},
    {"action": {"verb": "open.tab", "text": "bad"}},
    {"action": {"verb": "skill.request", "route": "x", "with": "all"}},
    {"source": {"route": "chip", "refresh_s": 15}},
])
def test_semantic_refusals_drop_one_entry_only(patch):
    bad = {**TEMPLATE, **patch, "id": "bad"}
    parsed = manifest([TEMPLATE, bad])
    clean, problems = validate_contributions(parsed)
    assert [item["id"] for item in clean] == ["simpler"]
    assert len(problems) == 1 and "contributes.bad" in problems[0] and "fix" in problems[0]
    assert parsed.contributes[1] == bad


@pytest.mark.parametrize("entry", [
    {**TEMPLATE, "title": "x" * 200, "label": "x" * 40, "icon": "sparkle", "order": -1}, CHIP,
    {**STT, "destination": "vendor:Example", "languages": ["auto", "ru"], "install_size": "~500 MB"},
])
def test_catalog_accepts_data_without_extension(entry):
    clean, problems = validate_contributions(manifest([entry]))
    assert not problems and clean[0]["id"] == entry["id"]
    assert clean[0]["render"] == {"kind": "declarative"}


@pytest.mark.parametrize("field,bad,good", [
    ("max_bytes", 0, 1), ("max_seconds", 0, 1), ("formats", ["audio/flac"], ["audio/ogg", "audio/mpeg", "audio/wav"]),
    ("formats", "audio/webm", ["audio/webm"]), ("destination", "vendor: ", "vendor:Example"), ("runtime", "other", "server"),
    ("provides", "video", "tts"),
])
def test_provider_limits_both_directions(field, bad, good):
    base = {key: value for key, value in STT.items() if key not in ("max_bytes", "max_seconds")}
    clean, problems = validate_contributions(manifest([{**base, field: bad}]))
    assert not clean and problems
    clean, problems = validate_contributions(manifest([{**base, field: good}]))
    assert clean and not problems


@pytest.mark.parametrize("seconds", [14, True, "60"])
def test_chip_poll_interval(seconds):
    clean, problems = validate_contributions(manifest([{**CHIP, "source": {"route": "chip", "refresh_s": seconds}}]))
    assert not clean and problems
    for bound in (15, 3600):
        assert not validate_contributions(manifest([{**CHIP, "source": {"route": "chip", "refresh_s": bound}}]))[1]


@pytest.mark.parametrize("kind,permissions", [("instruction", ()), ("instruction", ("page_module",)), ("extension", ())])
def test_page_code_requires_extension_and_permission(kind, permissions):
    assert validate_contributions(manifest([CLIENT], kind=kind, permissions=permissions))[1]
    assert not validate_contributions(manifest([CLIENT], kind="extension", permissions=["page_module"]))[1]


@pytest.mark.parametrize("entry", ["voice.js", "ui/voice.mjs", "ui//voice.js"])
def test_host_entry_paths(entry):
    bad = {**CLIENT, "render": {"kind": "host", "entry": entry}}
    assert validate_contributions(manifest([bad], kind="extension", permissions=["page_module"]))[1]
    assert not validate_contributions(manifest([CLIENT], kind="extension", permissions=["page_module"]))[1]


def test_preflight_reports_semantics_and_missing_host_entry(tmp_path):
    parsed = manifest([CLIENT], kind="extension", permissions=["page_module"])
    rows = _widget_schema_findings(tmp_path, parsed)
    assert rows[0]["item"] == "contributions_schema" and not rows[0]["ok"]
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui/voice.js").write_text("export function mount() {}")
    assert _widget_schema_findings(tmp_path, parsed)[0]["ok"]
    parsed.contributes.append({**TEMPLATE, "id": "bad", "action": {"verb": "send"}})
    assert "contributes.bad" in _widget_schema_findings(tmp_path, parsed)[0]["detail"]


def _search_manifest(block, *, contributes=(), kind="extension", permissions=("tool", "read_settings"),
                     keys=("FINDER_URL", "FINDER_KEY")):
    return parse_skill_manifest_text(json.dumps({
        "name": "demo", "type": kind, "description": "Test", "version": "1", "entry": "plugin.py",
        "permissions": list(permissions), "env_from_settings": list(keys), "contributes": list(contributes),
        "web_search_provider": block}))


def test_a_search_source_declares_one_exact_recipient_and_its_own_settings():
    parsed = _search_manifest(SEARCH)
    assert parsed.contributes == [] and parsed.raw_extra["web_search_provider"] == SEARCH  # an older parser keeps it
    clean, problems = validate_contributions(parsed)
    assert not problems and declares_search(parsed)
    assert clean == [{**SEARCH, "id": "search", "provides": "web_search", "label": "Finder", "icon": "", "order": 0,
                      "render": {"kind": "declarative"}}]
    fixed = {key: value for key, value in SEARCH.items() if key != "required_settings"}
    fixed["endpoint"] = {"url": "https://finder.example/v1"}
    clean, problems = validate_contributions(_search_manifest(fixed, permissions=("tool",), keys=()))
    assert not problems and clean[0]["endpoint"] == fixed["endpoint"] and clean[0]["required_settings"] == []
    clean, problems = validate_contributions(_search_manifest(SEARCH, contributes=[TEMPLATE]))
    assert not problems and [row["id"] for row in clean] == ["simpler", "search"]
    both = _search_manifest(SEARCH, contributes=[{**TEMPLATE, "id": "search"}])  # an entry may take the same id
    clean, problems = validate_contributions(both)
    assert not problems and declares_search(both)
    assert [(row["id"], row.get("provides")) for row in clean] == [("search", None), ("search", "web_search")]


@pytest.mark.parametrize("patch,manifest_facts", [
    ({"version": 2}, {}), ({"tool": "search"}, {}), ({"title": ""}, {}), ({"title": None}, {}), ({"endpoint": {}}, {}),
    ({"endpoint": {"url": "https://finder.example", "setting": "FINDER_URL"}}, {}),
    ({"endpoint": {"url": "https://user:word@finder.example"}}, {}), ({"endpoint": {"url": "ftp://finder.example"}}, {}),
    ({"endpoint": {"setting": "OTHER_URL"}}, {}), ({"required_settings": ["OTHER_KEY"]}, {}), ({"destination": "host"}, {}),
    ({"id": "search"}, {}), ({}, {"permissions": ("tool",)}), ({}, {"kind": "instruction"}),
])
def test_a_search_source_that_does_not_say_who_it_sends_to_is_dropped(patch, manifest_facts):
    parsed = _search_manifest({**SEARCH, **patch}, **manifest_facts)
    clean, problems = validate_contributions(parsed)
    assert [row for row in clean if row.get("provides") == "web_search"] == [] and not declares_search(parsed)
    assert len(problems) == 1 and problems[0].startswith("web_search_provider:")


def test_a_contributes_entry_declares_no_search_source():
    """``contributes`` keeps only what an older core accepts, so a search there is refused here as it is there."""
    parsed = manifest([{**SEARCH, "id": "search", "provides": "web_search"}], kind="extension",
                      permissions=["tool", "read_settings"])
    clean, problems = validate_contributions(parsed)
    assert clean == [] and "contributes.search" in problems[0] and not declares_search(parsed)


def test_preflight_judges_a_search_block_without_any_contributes(tmp_path):
    for block, ok in ((SEARCH, True), ({**SEARCH, "version": 2}, False), ("finder", False)):
        row = _widget_schema_findings(tmp_path, _search_manifest(block))[0]
        assert (row["item"], row["source"], row["ok"]) == ("contributions_schema", "manifest.web_search_provider", ok)
