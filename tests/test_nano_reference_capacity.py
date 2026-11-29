"""The Nano capacity lane's instrument, without tokenizer wheels or a model (the lane itself runs in context-gate)."""
import copy
import io
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import nano_reference_capacity as reference

FIXTURE_SKILL = b"""---
name: anti-slop
description: Fixture description.
version: 0.2.1
type: instruction
always_in_context: true
when_to_use: Fixture trigger.
model_experience:
  what_model_sees: Fixture experience line.
  token_effect: Fixture token effect.
---

Fixture instruction body.
"""


def test_the_limits_are_the_owner_and_council_numbers():
    """M(W) = W - 8192 - max(15000, ceil(3W/16)) - F - X (council 28.11) and Anton's 20 000 / 15 000 at 80 000."""
    limit, floor = reference.memory_limit, reference.work_floor
    assert [floor(w) for w in (65_536, 80_000, 128_000, 262_144)] == [15_000, 15_000, 24_000, 49_152]
    assert [limit(w, 36_808) for w in (65_536, 80_000, 128_000, 262_144)] == [5_536, 20_000, 59_000, 167_992]
    assert limit(80_000, 36_808, extra=500) == 19_500
    assert reference.FRAME_LIMIT == 36_808 and reference.REPLY_FLOOR == 8_192
    assert reference.GOVERNANCE_LIMIT == {"qwen35": 18_871, "gemma4": 19_264}


def test_tool_json_renders_as_hugging_face_renders_it():
    """Jinja's own tojson HTML-escapes <, >, & and ': the lane counted 50 467 Qwen tokens where the reference has 49 833."""
    schema = {"description": "Read <path> & return 'lines' — строки", "n": 1}
    assert reference.tojson(schema) == json.dumps(schema, ensure_ascii=False)
    assert reference.tojson(schema, indent=2, sort_keys=True) == json.dumps(schema, ensure_ascii=False, indent=2,
                                                                            sort_keys=True)


def test_span_ablation_removes_exactly_one_span_from_one_cell():
    rows = [{"role": "system", "content": "Head.\n\nMemory span.\n\nTail."},
            {"role": "user", "content": "Before\nWork item.\nAfter", "name": "owner"}]
    original = copy.deepcopy(rows)
    ablated, index = reference.remove_span(rows, "Work item.", role="user")
    assert rows == original and index == 1
    assert ablated == [original[0], {**original[1], "content": "Before\n\nAfter"}]
    memoryless, _ = reference.remove_span(rows, "Memory span.", role="system", index=0)
    assert memoryless[0]["content"] == "Head.\n\nTail."


@pytest.mark.parametrize("rows", [
    [{"role": "user", "content": "The full work is available at a reader."}],
    [{"role": "system", "content": "Work item."}, {"role": "user", "content": "Work item."}],
    [{"role": "user", "content": "Work item.\nWork item."}],
    [{"role": "assistant", "content": "Work item."}],
])
def test_span_ablation_refuses_pointers_duplicates_or_another_author(rows):
    with pytest.raises(ValueError, match="whole user span"):
        reference.remove_span(rows, "Work item.", role="user")


def _row(**overrides):
    return {"W": 71_000, "work": 15_058, "memory": 21_000, "F": 34_800, "governance": 18_100,
            "index_form": "outline", **overrides}


@pytest.mark.parametrize("overrides,expected", [
    ({}, []),
    ({"W": 80_000 - 8_192}, []),
    ({"W": 80_000 - 8_191}, ["input plus the reply floor exceeds the window"]),
    ({"work": 14_999}, ["work kept whole is under 15000"]),
    ({"index_form": "whole"}, ["did not yield to its outline"]),
    ({"refused": "exact_reply_shortfall"}, ["the start does not fit"]),
    ({"memory_parts_missing": ["marks"]}, ["memory parts not whole in the start: marks"]),
])
def test_a_start_fits_only_with_whole_work_its_reply_floor_and_the_outline_at_the_limit(overrides, expected):
    errors = reference.fit_problems(_row(**overrides), outline_required=True)
    assert len(errors) == len(expected) and all(word in error for word, error in zip(expected, errors))


@pytest.mark.parametrize("model,governance,frame,expected", [
    ("qwen35", 18_871, 36_808 - 0, 0),
    ("qwen35", 18_872, 34_800, 1),  # one token over the allowance: SYSTEM or BIBLE grew past it
    ("qwen35", 18_100, 36_808 - 771 + 1, 1),  # the unspent allowance still has to fit the frame budget
    ("gemma4", 19_264, 34_800, 0),
    ("gemma4", 19_265, 34_800, 1),
])
def test_the_ratchet_names_the_lost_guarantee(model, governance, frame, expected):
    errors = reference.frame_problems(_row(governance=governance, F=frame), model)
    assert len(errors) == expected
    assert all("Nano" in error and "20000" in error for error in errors)


def test_gibberish_is_deterministic_mixed_and_grows_by_prefix():
    text = reference.abracadabra("Nano identity", 9)
    assert text == reference.abracadabra("Nano identity", 9)
    assert reference.abracadabra("Nano identity", 12).startswith(text + "\n")
    lines = text.splitlines()
    assert len(lines) == 9 and all(any("а" <= ch <= "я" for ch in line) for line in lines[0::3])
    assert all(line.isascii() for line in lines[1::3]) and [json.loads(line)["id"] for line in lines[2::3]]


def test_a_seeded_part_is_whole_only_with_every_line_in_its_order():
    sent = "## Marks\n- [global; Main] first line\n  second line\n  third line — marked by mind"
    assert reference.whole_in_order("first line\nsecond line\nthird line", sent)
    assert not reference.whole_in_order("first line\nsecond line\nthird line, cut", sent)
    assert not reference.whole_in_order("second line\nfirst line", sent)
    seeded = {"marks": "first line\nsecond line\nthird line", "knowledge_index": ["note-00", "note-01"]}
    assert reference.missing_parts(seeded, sent + "\nnote-01 note-00") == []
    assert reference.missing_parts(seeded, sent + "\nnote-01") == ["knowledge_index"]


def test_a_probe_that_does_not_fit_is_reported_with_its_numbers(monkeypatch):
    """A refused probe is the profile's result: its facts are copied into the search, never the row itself, so the
    report is written and the lane exits 1 with the numbers."""
    refusal = {"estimated_input": 75_701, "reserve": 8_192, "window": 80_000, "deficit": 3_893}
    monkeypatch.setattr(reference, "run_profile", lambda *_a, **_kw: {
        "fixture": {"refused": "start_refused: MinimumViewUnfit", "refusal": refusal}})
    row, lines, search = reference.fill_to_limit({"fixture": (None, len)}, "work", FIXTURE_SKILL, "fixture")
    search.pop("row")
    row["search"] = search
    report = json.loads(json.dumps({"profiles": {"mature": {"fixture": row}}}))
    assert lines is None and report["profiles"]["mature"]["fixture"]["search"]["probe"]["refusal"] == refusal
    [error] = reference.limit_problems(row, lines, "fixture", "mature")
    assert "no fitting probe" in error and "75701" in error and "3893" in error


def _counter(seen):
    def count(messages, tools):
        seen.append(len(messages))
        return len(json.dumps([messages, tools], ensure_ascii=False)) // 3

    def tokens(text):
        return len(text) // 3

    return {"fixture": (count, tokens)}


WORK = "Controlled work item.\n" * 40


@pytest.mark.parametrize("present", [False, True])
def test_the_instrument_counts_the_planners_own_start(present):
    """A controlled counter checks the wiring on the real capture and planner; no claim about either HF tokenizer."""
    seen = []
    counters = _counter(seen)
    row = reference.run_profile("wiring", counters, WORK, FIXTURE_SKILL, sizes={}, present=present)["fixture"]
    assert not row.get("refused") and seen
    assert row["work"] > 0 and row["memory"] > 0 and row["F"] > 0 and row["index_form"] == "whole"
    assert set(row["governance_parts"]) == set(reference.GOVERNANCE_PARTS)
    assert abs(row["W"] - (row["F"] + row["memory"] + row["work"])) < 64  # the ablations add back up to the whole
    assert {"identity", "scratchpad", "knowledge_index", "owner_rules"} <= set(row["memory_part_tokens"])
    mature = reference.run_profile("wiring-mature", counters, WORK, FIXTURE_SKILL,
                                   sizes=reference.mature_sizes(12), present=present)["fixture"]
    assert set(reference.MEMORY_PARTS) == set(mature["memory_part_tokens"]) and mature["memory_parts_missing"] == []
    assert mature["memory"] > row["memory"] and mature["memory_outline"] <= mature["memory"]
    marked = reference.run_profile("wiring-marked", counters, WORK, FIXTURE_SKILL,
                                   sizes=reference.marked_sizes(40), present=present)["fixture"]
    assert marked["memory_parts_missing"] == [] and marked["memory_part_tokens"]["marks"] > \
        mature["memory_part_tokens"]["marks"]


def test_a_mark_cut_short_turns_the_lane_red():
    """Negative control: the rendered mark loses its tail, its line is still found, and only the whole-part check sees
    the loss (28.11: 87 characters cut from the seeded mark left both tokenizer lanes green)."""
    from ouroboros import memory_view

    render = memory_view._marks_text

    def cut(marks, **kwargs):
        return render([{**mark, "text": mark["text"][:-87]} for mark in marks], **kwargs)

    with patch.object(memory_view, "_marks_text", cut):
        row = reference.run_profile("wiring-cut", _counter([]), WORK, FIXTURE_SKILL, sizes=reference.mature_sizes(12),
                                    present=False)["fixture"]
    assert row["memory_parts_missing"] == ["marks"] and "marks" in row["memory_part_tokens"]
    assert any("memory parts not whole in the start: marks" in error for error in reference.fit_problems(row))


def _start(present, monkeypatch):
    """One reference start in the isolation ``run_profile`` gives it, its capture kept."""
    from ouroboros.test_environment import isolated_environment

    with tempfile.TemporaryDirectory(prefix="nano-reference-test-") as scratch:
        with patch.dict(os.environ, isolated_environment(Path(scratch), reference.ROOT), clear=True):
            return reference.capture_start(WORK, "fixture", _counter([])["fixture"][0], {"instruction": FIXTURE_SKILL},
                                           present=present, sizes={})


def test_the_instruction_is_drawn_by_the_products_own_renderers(monkeypatch):
    """Installed as an enabled, reviewed skill, the ordinary discovery hands it to the catalog and the always-on block:
    its card carries the manifest's model experience and the read hint the product adds for an addressed manifest."""
    from ouroboros.context_sections import _MANIFEST_READ

    observed = _start(True, monkeypatch)["observed"]
    system, core = observed["system"], observed["core"]
    [catalog] = [part for part in (*core.semi_stable_sections, *core.dynamic_head_sections, *core.dynamic_sections)
                 if part.section_id == "installed_skills"]
    assert "  Model experience: Fixture experience line." in catalog.full_text  # the full form; Nano may send its
    assert "  Token effect: Fixture token effect." in catalog.full_text        # operative one beside a reader
    assert system.count("\n- anti-slop (instruction, v0.2.1") == 1 and _MANIFEST_READ in system
    assert "Instructions: bucket='ouroboroshub', skill_name='anti-slop', path='SKILL.md'" in system
    assert system.count("### anti-slop (version 0.2.1)") == 1 and "Fixture instruction body." in system


def test_another_installations_server_changes_no_reference_count(monkeypatch):
    """The reference start reads no process table: a stray server on this machine leaves its request as it was."""
    from ouroboros import agent_startup_checks, context_health

    asked = []

    def stray(_env):
        asked.append(True)
        return {"status": "stray_processes", "processes": [{"pid": 4242}]}, 1

    monkeypatch.setitem(context_health._STRAY_PROBE_CACHE, "ts", 0.0)
    monkeypatch.setattr(agent_startup_checks, "check_stray_server_processes", stray)
    system = _start(False, monkeypatch)["observed"]["system"]
    assert not asked and "STRAY SERVER PROCESS" not in system


def test_a_probe_whose_work_moved_is_reported_with_its_numbers(monkeypatch):
    """A probe whose start gave the work a source prices no frame: the lane names it with its numbers and exits 1
    (Neon r2: ``probe["F"]`` raised KeyError and the lane exited 2)."""
    moved = {"W": 61_487, "work": 0, "work_moved": True, "memory_parts_missing": [], "reply_room": 18_513}
    monkeypatch.setattr(reference, "run_profile", lambda *_a, **_kw: {"fixture": dict(moved)})
    row, lines, search = reference.fill_to_limit({"fixture": (None, len)}, "work", FIXTURE_SKILL, "fixture")
    search.pop("row")
    row["search"] = search
    json.dumps(row)
    [error] = reference.limit_problems(row, lines, "fixture", "mature")
    assert lines is None and "moved the work to a source" in error and "61487" in error


def test_the_profiles_fill_to_the_promised_memory_whatever_frame_the_probe_measured(monkeypatch):
    """M = W - R - K(W) - 36 808 (20 000 at 80 000), the memory promised beside a frame at its allowance; the negative
    control still goes over this frame's own measured M(W) (Opus r1, K7)."""
    def tokens(text):
        return len(text) // 3

    def profile(_label, _counters, _text, _instruction, *, sizes, present=True, grow=False):
        memory = 9_000 + tokens(reference.abracadabra("Nano identity", sizes["identity"]))
        return {"fixture": {"F": 30_000, "memory": memory, "memory_outline": memory, "work": 15_058,
                            "W": 30_000 + memory + 15_058, "index_form": "outline", "memory_parts_missing": []}}

    monkeypatch.setattr(reference, "run_profile", profile)
    counters = {"fixture": (None, tokens)}
    row, lines, search = reference.fill_to_limit(counters, "work", FIXTURE_SKILL, "fixture")
    assert reference.PROMISED_M == 20_000 and row["target"] == row["M_promised"] == 20_000
    assert row["M_measured"] == 80_000 - 8_192 - 15_000 - 30_000
    assert 20_000 - reference.MATURE_BAND <= row["memory"] <= 20_000 and not reference.limit_problems(row, lines, "f", "m")
    over, _, _ = reference.fill_to_limit(counters, "work", FIXTURE_SKILL, "fixture", over=1_500, probe=search["row"])
    assert over["target"] == row["M_measured"] + 1_500 <= over["memory"]


def test_a_pinned_download_retries_once_then_names_what_it_could_not_fetch(monkeypatch, tmp_path, capsys):
    attempts = []

    def offline(url, timeout):
        attempts.append(url)
        raise OSError("network unreachable")

    monkeypatch.setattr(reference, "urlopen", offline)
    data = b"pinned reference bytes"
    with pytest.raises(OSError, match="could not download asset.bin after 2 attempts"):
        reference.read_pin(tmp_path / "asset.bin", (len(data), reference.sha(data)), "https://example.invalid/a", True)
    assert len(attempts) == 2 and not (tmp_path / "asset.bin").exists()
    monkeypatch.setattr("sys.argv", ["nano_reference_capacity.py", "--cache", str(tmp_path / "cache"), "--fetch"])
    assert reference.main() == 2
    assert "could not download tokenizer.json after 2 attempts" in capsys.readouterr().err


def test_a_pinned_download_survives_one_failure_and_replaces_a_mismatched_copy(monkeypatch, tmp_path):
    data = b"pinned reference bytes"
    pin, path = (len(data), reference.sha(data)), tmp_path / "asset.bin"
    path.write_bytes(b"stale reference bytes!")  # an older cache entry of another pin
    answers = [OSError("connection reset"), io.BytesIO(data)]

    def flaky(url, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(reference, "urlopen", flaky)
    assert reference.read_pin(path, pin, "https://example.invalid/a", True) == data and path.read_bytes() == data
    path.write_bytes(b"stale reference bytes!")
    with pytest.raises(ValueError, match="expected 22 bytes"):  # offline a mismatched copy is never trusted
        reference.read_pin(path, pin, "", False)


def test_the_local_recipe_installs_the_reference_versions_unhashed():
    """The hashed wheels are Linux x86_64 / Python 3.10 only (CI); locally the same versions install unhashed."""
    doc = reference.__doc__
    local = doc[doc.index("Locally"):doc.index("REFERENCE_DEPS checks")]
    assert "--require-hashes" not in local
    assert all(f"{name}=={version}" in local for name, version in reference.REFERENCE_DEPS.items())


def test_a_reference_profile_is_a_fresh_install_with_its_default_on_builtins(monkeypatch):
    """Every profile carries the default-on built-ins a new install gets, installed and turned on by their own path,
    so F prices the frame of a real fresh install (Opus r1, K1); their extensions run no process here."""
    from ouroboros.skill_builtin import default_on_names

    start = _start(False, monkeypatch)
    names = default_on_names(reference.ROOT / "skills")
    assert names and start["builtins"] == names
    assert all(f"\n- {name} (" in start["observed"]["system"] for name in names)
