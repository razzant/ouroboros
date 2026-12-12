"""The Nano capacity lane's instrument, without tokenizer wheels or a model (the lane itself runs in context-gate)."""
import ast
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
            "index_form": "outline", "max_tokens": 9_000, **overrides}


@pytest.mark.parametrize("overrides,expected", [
    ({}, []),
    ({"W": 80_000 - 8_192}, []),
    ({"W": 80_000 - 8_191}, ["input plus the reply floor exceeds the window"]),
    ({"max_tokens": 8_191}, ["the send asks for less than the reply floor: max_tokens 8191"]),  # r13 (Astra r12)
    # r14 (Astra r13): an index the start rendered whole that the sent request holds neither whole nor as its outline
    ({"index_form": "cut"}, ["neither whole nor as its outline", "did not yield to its outline"]),
    ({"work": 14_999}, ["work kept whole is under 15000"]),
    ({"index_form": "whole"}, ["did not yield to its outline"]),
    ({"refused": "context_overflow", "W": 73_396}, ["the start does not fit: context_overflow (exact input 73396"]),
    ({"refused": "start_refused: MinimumViewUnfit", "refusal": {"estimated_input": 75_701, "reserve": 8_192,
                                                                "window": 80_000, "deficit": 3_893}},
     ["the start does not fit: start_refused: MinimumViewUnfit"]),
    ({"refused": "start_refused: MinimumViewUnfit",  # the request fits; the frame with its work room does not
      "refusal": {"estimated_input": 60_000, "reserve": 8_192, "window": 80_000, "deficit": 0, "fixed_input": 57_000,
                  "work_room": 15_000}}, ["the start does not fit: start_refused: MinimumViewUnfit"]),
    ({"memory_parts_missing": ["marks"]}, ["memory parts not whole in the start: marks"]),
])
def test_a_start_fits_only_with_whole_work_its_reply_floor_and_the_outline_at_the_limit(overrides, expected):
    errors = reference.fit_problems(_row(**overrides), outline_required=True)
    assert len(errors) == len(expected) and all(word in error for word, error in zip(expected, errors))


@pytest.mark.parametrize("model,governance,frame,expected", [
    ("qwen35", 18_871, 36_808 - 0, 0),
    ("qwen35", 18_872, 34_800, 1),  # one token over the allowance: SYSTEM or BIBLE grew past it
    ("qwen35", 18_100, 36_808 - 771 + 1, 0),  # r5: 36 808 is the frame that leaves 20 000, not a threshold
    ("gemma4", 19_264, 37_700, 0),
    ("gemma4", 19_265, 34_800, 1),
])
def test_the_ratchet_names_the_lost_guarantee(model, governance, frame, expected):
    errors = reference.frame_problems(_row(governance=governance, F=frame), model)
    assert len(errors) == expected
    assert all("Nano" in error and "20000" in error for error in errors)


def test_the_frame_reference_adds_up_and_its_tolerance_is_a_measured_spread():
    for numbers in reference.FRAME_REFERENCE.values():
        assert sum(numbers[name] for name in reference.FRAME_PARTS) == numbers["F"]
    assert 50 <= reference.FRAME_TOLERANCE <= 150 and reference.FRAME_TOLERANCE % 50 == 0


@pytest.mark.parametrize("machine", [0, 469])
@pytest.mark.parametrize("grown,expected", [(0, 0), (reference.FRAME_TOLERANCE, 0), (reference.FRAME_TOLERANCE + 1, 1)])
def test_a_fresh_first_round_frame_may_grow_only_by_its_tolerance(grown, expected, machine):
    """r5: a fresh install's first-round frame is held to its measured reference; a growth past the tolerance names
    each part's share of it, since every token comes out of M(W). This machine's own strings never count."""
    base = reference.FRAME_REFERENCE["qwen35"]
    parts = {name: base[name] for name in reference.FRAME_PARTS} | {"machine": machine}
    parts["round_facts"] += grown
    errors = reference.frame_ratchet_problems({"F": base["F"] + grown + machine, "frame_parts": parts}, "qwen35")
    assert len(errors) == expected
    assert all(f"round_facts {parts['round_facts']} (+{grown})" in error and "M(W)" in error for error in errors)
    for error in errors:  # r9: how to accept it, with this run's entry ready to paste into FRAME_REFERENCE
        hint, entry = error.split("\n  ")[1].split("; this run: ")
        assert "re-measure FRAME_REFERENCE in scripts/nano_reference_capacity.py: three runs" in hint
        [(model, numbers)] = ast.literal_eval("{" + entry + "}").items()
        assert model == "qwen35" and numbers["F"] == base["F"] + grown == sum(numbers[n] for n in reference.FRAME_PARTS)


@pytest.mark.parametrize("volume,sep", [("", "/"), ("C:", "\\")])  # a POSIX host's paths, a Windows host's
def test_the_machine_part_is_this_machines_own_strings_and_nothing_else(volume, sep):
    """Paths, git head and branch, platform, disk reading and runtime versions from the start's runtime facts become
    fixed stand-ins everywhere in the system text; a facts row that does not read back is refused. On any host, a
    Windows host's paths too (#4528's Windows leg): written as they are and, in the JSON facts row, with their
    backslashes doubled; the path under a stand-in reads as on a POSIX host."""
    def under(root, *parts):
        return sep.join((root, *parts))

    repo = under(volume, "Users", "someone", "работа", "ouroboros")
    profile = under(volume, "var", "tmp", "nano-reference-x1")
    facts = {"context_captured_at": "2026-01-01T00:00:00+00:00", "repo_dir": repo,
             "drive_root": under(profile, "data"), "git_head": "ab" * 20, "git_branch": "feat/x",
             "runtime_env": {"platform": "darwin"}, "storage": {"free_gb": 187.2, "disk_read_at": "now"},
             "vitals": {"runtime": "python 3.10.20, sqlite 3.53.1"}}
    line = json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    system = (f"Head.\n## Identity (already loaded from `{under(profile, 'data', 'memory', 'identity.md')}`)\n"
              f"Source: `{under(repo, 'docs', 'DESIGN.md')}`.\n{line}\nTail.")
    rows = [{"role": "system", "content": system}, {"role": "user", "content": "Work /Users/someone stays."}]
    [free_system, user] = reference.machine_free(rows)
    assert user == rows[1] and "Head." in free_system["content"] and "Tail." in free_system["content"]
    machine = (under(volume, "Users", "someone", "работа"), profile)  # as written, then as the JSON row holds them
    for gone in (*machine, *(json.dumps(form, ensure_ascii=False)[1:-1] for form in machine), "ab" * 20, "feat/x",
                 "darwin", "187.2", "3.10.20"):
        assert gone not in free_system["content"]
    stands = json.loads(free_system["content"].split("\n")[3])
    assert stands["repo_dir"] == "/ouroboros/repo" and stands["drive_root"] == "/ouroboros/profile/data"
    assert "/ouroboros/profile/data/memory/identity.md" in free_system["content"]
    assert "Source: `/ouroboros/repo/docs/DESIGN.md`." in free_system["content"] and "\\" not in free_system["content"]
    with pytest.raises(ValueError, match="does not read back"):
        reference.machine_free([{"role": "system", "content": line.replace(":", ": ", 1)}])


def test_only_this_machines_disk_numbers_stand_in_any_other_storage_fact_is_compared():
    """r6 (Astra r2): only the four numbers ``disk_view`` reads become stand-ins; any other storage fact, nested or not,
    stays in the comparison: a nested text of 1 and of 5 000 characters no longer normalize to the same request."""
    disk = ("free_bytes", "free_gb", "volume_total_bytes", "volume_total_gb")

    def normalized(note):
        facts = {"context_captured_at": "2026-01-01T00:00:00+00:00", "repo_dir": "/Users/someone/ouroboros",
                 "drive_root": "/var/tmp/nano-reference-x1/data", "git_head": "ab" * 20, "git_branch": "feat/x",
                 "runtime_env": {"platform": "darwin"}, "storage": {
                     **dict(zip(disk, (187_200_000_000, 187.2, 994_662_584_320, 994.7))), "disk_read_at": "now",
                     "bytes": 4_096, "holds": {"retirer": {"why": note}}}}
        rows = [{"role": "system", "content": "Head.\n" + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))}]
        return json.loads(reference.machine_free(rows)[0]["content"].split("\n")[1])["storage"]

    short, long = normalized("x"), normalized("x" * 5_000)
    assert short != long and long["holds"] == {"retirer": {"why": "x" * 5_000}}
    assert {key: short[key] for key in disk} == dict.fromkeys(disk, 0)
    assert short["bytes"] == 4_096 and short["disk_read_at"] == "now"


def test_the_sqlite_gate_and_the_content_hashes_stand_in_so_two_machines_frames_compare():
    """r11 (CI run 46296967029): its frame was 185 characters longer than this Mac's, by the runtime facts' ``wal_gate``
    (that SQLite lacks the WAL-reset fix), and the checkpoint and WORLD hashes that the repository path, OS, user and
    date feed differed. Requests that differ only there normalize to the same text; any other fact stays compared."""
    def request(gate, digest, boot="ok"):
        vitals = {"runtime": "python 3.10.22, sqlite 3.45.1", **({"wal_gate": gate} if gate else {}), "boot": boot}
        facts = {"context_captured_at": "2026-01-01T00:00:00+00:00", "repo_dir": "/r", "drive_root": "/d/data",
                 "git_head": "ab" * 20, "git_branch": "feat/x", "runtime_env": {"platform": "linux"}, "vitals": vitals}
        system = (f"Head.\n{json.dumps(facts, ensure_ascii=False, separators=(',', ':'))}\nread_file(root='artifact_store', "
                  f"path='source_handles/context_checkpoints/host-world-{digest}.md')\n"
                  f"memory_read(source='world', version='{digest[::-1]}')")
        return [{"role": "system", "content": system}, {"role": "user", "content": "Work."}]

    mac = reference.machine_free(request("", "c2" * 32))
    ci = reference.machine_free(request("WAL needs a SQLite with the WAL-reset fix (3.51.3+)", "8f" * 32))
    assert mac == ci and "wal_gate" not in mac[0]["content"] and mac[0]["content"].count("0" * 64) == 2
    assert json.loads(mac[0]["content"].split("\n")[1])["vitals"] == {"runtime": "python, sqlite", "boot": "ok"}
    assert reference.machine_free(request("", "c2" * 32, boot="late")) != mac  # any other runtime fact stays compared


def test_a_frame_over_36808_is_said_with_its_memory_limit_never_failed():
    assert reference.limit_note("mature", "gemma4", {"M_test": 20_000}) is None
    assert reference.limit_note("mature", "gemma4", {"M_test": 19_858}) == \
        "M(80 000) = 19 858 на gemma4: рамка больше 36 808 на 142 (mature)"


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
    def count(messages, tools, arguments=None):
        seen.append(len(messages))
        return len(json.dumps([messages, tools], ensure_ascii=False)) // 3

    def tokens(text):
        return len(text) // 3

    return {"fixture": (count, tokens)}


WORK = "Controlled work item.\n" * 40


def test_dump_writes_the_fresh_frame_the_ratchet_counts(tmp_path, monkeypatch):
    """--dump (r10; r12, Astra r11 3): each tokenizer's fresh F as the ratchet counts it: its governance prefix (SYSTEM,
    BIBLE, the Body Map) as sent, a digest in it too, the rest with this machine's strings stood in, no work. A counter
    of the rendered spaces adds up exactly: the dump's count is the ratchet's F without the machine part."""
    from ouroboros import context

    read, digest = context._read_governance_source, "ab" * 32

    def with_digest(env, path, fallback=""):  # the Body Map's address carries such a digest on a real install
        text, source = read(env, path, fallback)
        return (f"{text}\n\nA governance digest: {digest}." if path == "BIBLE.md" else text), source

    monkeypatch.setattr(context, "_read_governance_source", with_digest)

    def count(messages, tools, text=False, arguments=None):
        rendered = json.dumps([messages, tools], ensure_ascii=False)
        return rendered if text else rendered.count(" ")

    row = reference.run_profile("wiring", {"fixture": (count, lambda text: text.count(" "))}, WORK, FIXTURE_SKILL,
                                sizes={}, dump=tmp_path)["fixture"]
    [path] = tmp_path.iterdir()
    dumped = path.read_text(encoding="utf-8")
    assert path.name == "fixture.txt" and json.dumps(WORK)[1:-1] not in dumped
    assert "/ouroboros/repo" in dumped and str(reference.ROOT) not in dumped
    assert dumped.count(" ") == row["F"] - row["frame_parts"]["machine"]  # the text the ratchet counts
    assert f"A governance digest: {digest}." in dumped  # the governance prefix as sent, its digest never stood in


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
    assert set(row["frame_parts"]) == {*reference.FRAME_PARTS, "machine"}
    assert sum(row["frame_parts"].values()) == row["F"]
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


def _start(present, monkeypatch, sizes=None):
    """One reference start in the isolation ``run_profile`` gives it, its capture kept."""
    from ouroboros.test_environment import isolated_environment

    with tempfile.TemporaryDirectory(prefix="nano-reference-test-") as scratch:
        with patch.dict(os.environ, isolated_environment(Path(scratch), reference.ROOT), clear=True):
            try:
                return reference.capture_start(WORK, "fixture", _counter([])["fixture"][0],
                                               {"instruction": FIXTURE_SKILL}, present=present, sizes=sizes or {})
            finally:
                reference.release_profile(scratch)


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
    assert "\n  Instructions: bucket='ouroboroshub'\n" in system  # the card's bucket; the statement names the rest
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
    moved = {"W": 61_487, "work": 0, "work_moved": True, "memory_parts_missing": [], "reply_room": 18_513,
             "max_tokens": 18_513}
    monkeypatch.setattr(reference, "run_profile", lambda *_a, **_kw: {"fixture": dict(moved)})
    row, lines, search = reference.fill_to_limit({"fixture": (None, len)}, "work", FIXTURE_SKILL, "fixture")
    search.pop("row")
    row["search"] = search
    json.dumps(row)
    [error] = reference.limit_problems(row, lines, "fixture", "mature")
    assert lines is None and "moved the work to a source" in error and "61487" in error


@pytest.mark.parametrize("frame", [30_000, 37_000])
def test_the_profiles_fill_to_the_memory_their_measured_frame_leaves_up_to_the_promise(monkeypatch, frame):
    """M_test = min(20 000, M(W) of the probe's frame) (r5): the promise beside a frame up to 36 808, what a larger one
    leaves; the negative control still goes over this frame's own measured M(W) (Opus r1, K7)."""
    def tokens(text):
        return len(text) // 3

    def profile(_label, _counters, _text, _instruction, *, sizes, present=True, grow=False, again=False):
        memory = 9_000 + tokens(reference.abracadabra("Nano identity", sizes["identity"]))
        return {"fixture": {"F": frame, "memory": memory, "memory_outline": memory, "work": 15_058,
                            "W": frame + memory + 15_058, "index_form": "outline", "memory_parts_missing": [],
                            "max_tokens": 8_192}}

    monkeypatch.setattr(reference, "run_profile", profile)
    counters = {"fixture": (None, tokens)}
    row, lines, search = reference.fill_to_limit(counters, "work", FIXTURE_SKILL, "fixture")
    measured = 80_000 - 8_192 - 15_000 - frame
    assert reference.PROMISED_M == row["M_promised"] == 20_000 and row["M_measured"] == measured
    assert row["target"] == row["M_test"] == min(20_000, measured)
    assert row["M_test"] - reference.MATURE_BAND <= row["memory"] <= row["M_test"]
    assert not reference.limit_problems(row, lines, "f", "m")
    assert (reference.limit_note("mature", "fixture", row) is None) == (measured >= 20_000)
    over, _, _ = reference.fill_to_limit(counters, "work", FIXTURE_SKILL, "fixture", over=1_500, probe=search["row"])
    assert over["target"] == row["M_measured"] + 1_500 <= over["memory"]


def test_the_overflow_control_grows_from_the_measured_at_limit_profile(monkeypatch):
    """11.12: the control's target was priced on the probe's frame, but the profile it seeds runs with the Body Map
    yielded under pressure — a smaller frame, a larger M(W) — so both models sent the "overflow" whole (Qwen 23 585
    under its own M(W) 24 187) and the lane went red on a control that overflowed nothing. Priced on the measured
    at-limit profile, over its own frame, the same yield leaves the target genuinely over the seeded profile's
    M(W): the start refuses for its size, the control the lane accepts."""
    monkeypatch.setattr(reference, "abracadabra", lambda _label, lines: ("ф" * 299 + "\n") * lines)

    def tokens(text):
        return len(text) // 3

    def profile(label, counters, _text, _instruction, *, sizes, present=True, grow=False, again=False, dump=None):
        memory = 1_000 + 100 * sizes["identity"]
        frame = 3_400 if label.endswith("-probe") else 1_600  # the probe's small profile holds the fuller Body Map
        row = {"F": frame, "memory": memory, "memory_outline": memory, "work": 15_058,
               "W": frame + memory + 15_058, "index_form": "outline", "memory_parts_missing": [],
               "max_tokens": 8_192}
        return {model: ({"refused": "context_overflow", "W": row["W"]}
                        if row["W"] + reference.REPLY_FLOOR > reference.WINDOW else row) for model in counters}

    monkeypatch.setattr(reference, "run_profile", profile)
    counters = {"fixture": (None, tokens)}
    mature, lines, search = reference.fill_to_limit(counters, "work", FIXTURE_SKILL, "fixture")
    probe = search.pop("row")
    assert lines is not None and mature["M_measured"] == 55_208  # 56 808 - the yielded frame 1 600
    old, _, _ = reference.fill_to_limit(counters, "work", FIXTURE_SKILL, "fixture",
                                        over=reference.OVERFLOW_MARGIN, probe=probe)
    assert not old.get("refused") and old["memory"] <= old["M_measured"]  # sent whole, under its own M(W)
    [error] = reference.overflow_problems(old, reference.fit_problems(old))
    assert "nothing overflowed" in error and str(old["memory"]) in error  # the lane names its own control
    new, _lines, new_search = reference.fill_to_limit(counters, "work", FIXTURE_SKILL, "fixture",
                                                      over=reference.OVERFLOW_MARGIN, baseline=mature)
    new_search.pop("row")
    assert new["refused"] == "context_overflow" and new["W"] + reference.REPLY_FLOOR > reference.WINDOW
    assert reference.fit_problems(new) and not reference.overflow_problems(new, reference.fit_problems(new))
    assert new["target"] == mature["M_measured"] + reference.OVERFLOW_MARGIN
    assert new_search == {"baseline": {"F": 1_600, "memory": 19_700, "memory_outline": 19_700,
                                        "index_form": "outline", "W": 36_358},
                          "baseline_lines": mature["identity_lines"], "baseline_M": 55_208}


def test_a_sent_control_under_its_own_frames_limit_is_the_lanes_own_failure():
    """11.12: both overflow controls were sent whole — Qwen 23 585 under its own M(W) 24 187 — and the lane called
    that "memory over M(W) fit", as though the product had missed an overflow. A sent profile whose memory sits
    under its own frame's measured M(W) never overflowed: the lane names its own mis-seeded control; genuinely
    over its own limit, the product error stands."""
    row = {"W": 71_264, "work": 15_058, "memory": 23_585, "M_measured": 24_187, "target": 23_537,
           "memory_parts_missing": [], "index_form": "outline", "max_tokens": 8_736}
    [error] = reference.overflow_problems(row, reference.fit_problems(row))
    assert "nothing overflowed" in error and "23585" in error and "24187" in error
    [error] = reference.overflow_problems({**row, "memory": 25_701}, reference.fit_problems({**row, "memory": 25_701}))
    assert "the lane cannot see an overflow" in error and "nothing overflowed" not in error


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


def test_an_oversized_cache_file_is_read_only_one_byte_past_its_pin(monkeypatch, tmp_path):
    """r8 (Astra r3): a cached copy is read at most to one byte past its pinned size, so a huge or corrupt file never
    loads whole before it is refused offline or replaced by --fetch (r6 read the whole file, then cut it)."""
    data = b"pinned reference bytes"
    pin, path = (len(data), reference.sha(data)), tmp_path / "asset.bin"
    real_open, reads = Path.open, []

    class Counted:  # the cached file's reads, by bytes asked and bytes returned
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def read(self, size=-1):
            chunk = self.handle.read(size)
            reads.append((size, len(chunk)))
            return chunk

    def counted_open(self, mode="r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        return Counted(handle) if self == path and "r" in mode else handle

    monkeypatch.setattr(Path, "open", counted_open)
    for fetch in (False, True):
        path.write_bytes(b"x" * (len(data) * 10_000))  # a corrupt cache entry far past its pin
        reads.clear()
        monkeypatch.setattr(reference, "urlopen", lambda url, timeout: io.BytesIO(data))
        if fetch:  # a size mismatch still downloads the pinned bytes and replaces the copy
            assert reference.read_pin(path, pin, "https://example.invalid/a", True) == data
            with real_open(path, "rb") as replaced:
                assert replaced.read() == data
        else:  # offline it is refused, never trusted
            with pytest.raises(ValueError, match="expected 22 bytes"):
                reference.read_pin(path, pin, "", False)
        assert reads == [(len(data) + 1, len(data) + 1)]


def test_the_local_recipe_installs_the_reference_versions_unhashed():
    """The hashed wheels are Linux x86_64 / Python 3.10 only (CI); locally the same versions install unhashed."""
    doc = reference.__doc__
    local = doc[doc.index("Locally"):doc.index("REFERENCE_DEPS checks")]
    assert "--require-hashes" not in local
    assert all(f"{name}=={version}" in local for name, version in reference.REFERENCE_DEPS.items())


def test_a_reference_profile_is_a_fresh_install_with_its_default_on_builtins(monkeypatch):
    """Every profile carries the default-on built-ins a new install gets, installed and turned on by their own path,
    so F prices the frame of a real fresh install (Opus r1, K1); their extensions load in this process and the tools
    they register stand in the start as on a running one (r4, item 5), with no extension process started."""
    from ouroboros import extension_process_runner
    from ouroboros.contracts import skill_manifest
    from ouroboros.skill_builtin import default_on_names

    def no_child(*_args, **_kwargs):
        raise AssertionError("an extension process was started")

    monkeypatch.setattr(extension_process_runner, "catalog_extension_surfaces", no_child)
    start = _start(False, monkeypatch)
    with patch.object(skill_manifest, "host_platform", lambda: reference.REFERENCE_PLATFORM):  # the gate's, any host
        names = default_on_names(reference.ROOT / "skills")
    system = start["observed"]["system"]
    assert names and start["builtins"] == names
    assert all(f"\n- {name} (" in system for name in names)
    assert all(tool in system for tool in start["extension_tools"])  # the Nano connections map names each


def test_every_host_counts_the_reference_platforms_profile(monkeypatch):
    """#4528's post-merge Windows leg (run 47563723013): the product reads a built-in's manifest ``os`` against its
    host, so a Windows host's default-on built-ins hold windows_computer_use where Linux holds unix_computer_use, and
    that one starts only with its packages in an extension process. Every host counts the context gate's profile:
    taken as Windows, its built-ins, the tools they register and its frame are those taken as Linux, and no package
    is installed for it."""
    from ouroboros import storage
    from ouroboros.contracts import skill_manifest
    from ouroboros.marketplace import isolated_deps
    from ouroboros.skill_builtin import default_on_names

    def no_package(*_args, **_kwargs):
        raise AssertionError("the reference profile installs no package")

    monkeypatch.setattr(isolated_deps, "install_isolated_dependencies", no_package)
    # One disk reading for both starts: free space crossing a decimal boundary between them moves the governance
    # estimate by a token (#4945's review), which is the disk's change, not the host's.
    reading = {"free_bytes": 187_200_000_000, "total_bytes": 994_662_584_320, "observed_at": "2026-01-01T00:00:00+00:00"}
    monkeypatch.setattr(storage, "_volume", lambda _path: dict(reading))
    count, tokens = _counter([])["fixture"]

    def taken_as(host):
        monkeypatch.setattr(skill_manifest, "host_platform", lambda: host)
        start = _start(False, monkeypatch)
        row = reference.decompose(count, tokens, start, "fixture", WORK)
        frame = {part: size for part, size in row["frame_parts"].items() if part != "machine"}  # as the ratchet counts
        return default_on_names(reference.ROOT / "skills"), (start["builtins"], start["extension_tools"], frame)

    (windows_offer, windows), (linux_offer, linux) = taken_as("win32"), taken_as("linux")
    assert "windows_computer_use" in windows_offer and "unix_computer_use" not in windows_offer  # the host's own offer
    assert linux[0] == linux_offer and "unix_computer_use" in linux_offer and sum(linux[2].values()) > 0
    assert windows == linux


def test_a_released_profile_holds_no_store_file(monkeypatch):
    """#4945's review: a start leaves the profile's current and usage stores open, and Windows refuses to remove a
    folder with an open file below it (WinError 32), so the profile is released before its folder goes: after
    ``release_profile`` this process holds no store connection below it."""
    from ouroboros import store

    def open_below(scratch):
        root = os.path.join(os.path.realpath(scratch), "")
        return sorted(os.path.relpath(os.path.realpath(name), root) for pool in list(store._CONNECTION_POOLS)
                      for name, entry in list(pool.entries.items())
                      if entry.conn is not None and os.path.realpath(name).startswith(root))

    release, held = reference.release_profile, []

    def audited(scratch):
        before = open_below(scratch)
        release(scratch)
        held.append((before, open_below(scratch)))

    monkeypatch.setattr(reference, "release_profile", audited)
    _start(False, monkeypatch)
    [(before, after)] = held
    assert before and all(name.endswith(".sqlite") for name in before)  # the start did hold its stores
    assert after == []


@pytest.fixture
def first_round_overflow(monkeypatch, request):
    """Produce a true round refusal after any optional DESIGN offer, with no alternate index form."""
    from ouroboros import context_layout

    design = getattr(request, "param", False)
    if not design:
        monkeypatch.setattr(context_layout, "author_design_source", lambda *_: (None, False))
    # The full chapter fits at the reply floor alone but leaves no room for the memory/work reserves.
    # Only the next candidate overflows; its different count cannot be mistaken for the chapter's.
    prefix = (reference.WINDOW - reference.REPLY_FLOOR, reference.WINDOW) if design else (reference.WINDOW,)
    measurements = iter(prefix)
    count, tokens = _counter([])["fixture"]
    in_round = False
    real = reference.first_round

    def first_round(llm, registry, ctx, plan, tools, task, drive):
        nonlocal in_round
        price = plan.start_index_forms
        assert price is not None and bool(price.design) == design and price.next_index is None
        assert not price.design or price.design.outline_price.next_index is None
        in_round = True
        try:
            return real(llm, registry, ctx, plan, tools, task, drive)
        finally:
            in_round = False

    def inflated(messages, tools, arguments=None):
        if in_round and (measurement := next(measurements, None)) is not None:
            return measurement
        return count(messages, tools)

    monkeypatch.setattr(reference, "first_round", first_round)
    return inflated, tokens, {**reference.mature_sizes(12), "notes": 0}, prefix


def test_a_start_refused_before_dispatch_is_the_rounds_own_recovery(first_round_overflow):
    """The first exact count over the window refuses before dispatch; the product's own round runs its refusal passes
    and their smaller retry is the start the lane decomposes (r4: the lane checks what the product does)."""
    inflated, tokens, sizes, _ = first_round_overflow
    row = reference.run_profile("wiring-refused", {"fixture": (inflated, tokens)}, WORK, FIXTURE_SKILL,
                                sizes=sizes, present=False)["fixture"]
    rounds = row["round"]
    assert not row.get("refused") and rounds["refused_first"] and rounds["sent"] == 1
    assert rounds["counts"][0] == reference.WINDOW and rounds["counts"][-1] == row["W"] < reference.WINDOW
    assert "context_memory_coarsened" in rounds["passes"]
    assert row["memory_parts_missing"] == [] and not row.get("work_moved") and row["work"] > 0  # whole, the fixture's


@pytest.mark.parametrize("effort,arguments", [("none", {"enable_thinking": False}),
                                              ("medium", {"enable_thinking": True})])
def test_every_count_renders_the_request_with_its_own_template_arguments(monkeypatch, effort, arguments):
    """r16 (Astra r15): the reference count rendered every request with ``enable_thinking=False`` while the round, at
    the task's effort (medium), sends none: Qwen's count of what it sends came 2 tokens over its server's, and at the
    window's edge the lane refused (71 810) what the product admits (71 808). The start is planned at its round's
    effort, and every count (the server's, its usage, the capture's recount, the decomposition's) renders the request
    with the template arguments it carries (since #4711 Main's own work switches reasoning on at any effort but
    none)."""
    from ouroboros import agent_dispatch

    count, tokens = _counter([])["fixture"]
    seen = []

    def recorded(messages, tools, text=False, arguments=None):
        seen.append(arguments)
        return count(messages, tools)

    monkeypatch.setattr(agent_dispatch, "_initial_effort_for", lambda _task, _kind: effort)
    row = reference.run_profile("wiring-effort", {"fixture": (recorded, tokens)}, WORK, FIXTURE_SKILL, sizes={},
                                present=False)["fixture"]
    assert not row.get("refused") and row["round"]["cold_count"] and len(seen) > 4  # the cold count among them
    assert all(given == arguments for given in seen), seen  # 7af098ca: None, a fixed enable_thinking=False inside


@pytest.mark.parametrize("first_round_overflow", [False, True], indirect=True, ids=["ordinary", "after-design-yield"])
def test_the_band_reply_ceiling_is_the_original_requests_not_a_retrys(first_round_overflow):
    """r16 (Astra r15): the ceiling the band pins its reply to was the one the send's own reply rule was asked for the
    sent request, so a retry asking less one step before its send (8 193 in her band_upstream.py) made its own ask the
    ceiling, exit 0. Keep the first exact reply decision: an earlier offer can yield without making one, and the
    passes' retry asks only 8 192 while the ceiling stays the original's quarter window."""
    from ouroboros.test_environment import isolated_environment

    inflated, _, sizes, prefix = first_round_overflow
    with tempfile.TemporaryDirectory(prefix="nano-reference-test-") as scratch:
        with patch.dict(os.environ, isolated_environment(Path(scratch), reference.ROOT), clear=True):
            try:
                start = reference.capture_start(WORK, "fixture", inflated, {"instruction": FIXTURE_SKILL},
                                                present=False, sizes=sizes)
            finally:
                reference.release_profile(scratch)
    prepared = start["prepared"]["fixture"]
    rounds = start["round"]
    assert rounds["counts"][:len(prefix)] == list(prefix) and rounds["counts"][-1] < reference.WINDOW
    assert rounds["sent"] == 1 and "context_memory_coarsened" in rounds["passes"]
    assert prepared["max_tokens"] == reference.REPLY_FLOOR
    assert prepared["reply_ceiling"] == 20_000  # 7af098ca: 8 192, the retry's own ask


def _second(counts=(70_914,), **overrides):
    """A second start's facts as ``run_profile`` records them: its ``round_facts`` over its request's decomposition."""
    counts = list(counts)
    return {"sent": 1, "counts": counts, "first_count": counts[0] if counts else None, "refused_first": len(counts) > 1,
            "cold_count": None, "plan_counts": 0, "W": counts[-1] if counts else 70_914, "work": 15_058, "memory_parts_missing": [],
            "max_tokens": 8_192, **overrides}


@pytest.mark.parametrize("second,expected", [
    (None, []),
    (_second(), []),
    (_second(sent=2), ["the second start sent 2 requests"]),
    (_second((74_998, 70_293)), ["counted [74998, 70293] at send"]),
    (_second((54_950, 50_403)), ["counted [54950, 50403] at send"]),  # optional DESIGN, neither exceeds the reply bound
    (_second((73_946,), sent=0, refused="context_overflow", refused_first=True),
     ["the second start sent nothing: the start does not fit: context_overflow (exact input 73946"]),
    (_second((71_809,)), ["the second start: input plus the reply floor exceeds the window"]),
    # r6 (Astra r2): what the second request holds, read as the first's, and its counts
    (_second((1_000,), work=0, work_moved=True), ["the second start: the start moved the work to a source"]),
    (_second((61_000,), work=4_000), ["the second start: work kept whole is under 15000: 4000"]),
    (_second(memory_parts_missing=["marks"]), ["the second start: memory parts not whole in the start: marks"]),
    (_second(()), ["the second start counted [] at send after a cold count of None"]),
    (_second(cold_count=89_223), ["the second start counted [70914] at send after a cold count of 89223"]),
    # r12 (Astra r11, 4): a count of its refused minimum view is a count before its send too
    (_second(rescue_count=70_716), ["the second start counted [70914] at send after a cold count of None and a rescue count of "
                                    "70716"]),
    (_second((67_000,), plan_counts=1, whole_probe_count=66_600), ["whole-offer count 66600, 1 planning counts"]),
    (_second(plan_counts=1), ["1 planning counts"]),
    (_second(whole_probe_count=66_600), ["whole-offer count 66600"]),
])
def test_a_second_start_plans_with_what_the_first_send_taught(second, expected):
    errors = reference.second_problems({} if second is None else {"second": second})
    assert len(errors) == len(expected) and all(word in error for word, error in zip(expected, errors))


def test_a_second_start_that_loses_a_memory_part_turns_the_lane_red():
    """r6 (Astra r2): the second start's sent request is decomposed as the first's: one exact count with no cold
    recount, the work and the six memory parts whole; a mark cut short in it alone is seen (r5 kept its numbers)."""
    from ouroboros import memory_view

    render, real = memory_view._marks_text, reference.capture_start
    cut = {"second": False}

    def cut_marks(marks, **kwargs):
        return render([{**mark, "text": mark["text"][:-87]} for mark in marks] if cut["second"] else marks, **kwargs)

    def capture(*args, installed=None, **kwargs):
        cut["second"] = installed is not None
        return real(*args, installed=installed, **kwargs)

    for lose in (False, True):
        with patch.object(memory_view, "_marks_text", cut_marks if lose else render), \
                patch.object(reference, "capture_start", capture):
            row = reference.run_profile("wiring-again", _counter([]), WORK, FIXTURE_SKILL,
                                        sizes=reference.mature_sizes(12), present=False, again=True)["fixture"]
        second = row["second"]
        assert second["sent"] == 1 and len(second["counts"]) == 1 and second["cold_count"] is None
        assert second["work"] > 0 and abs(second["work"] - row["work"]) <= 1 and row["memory_parts_missing"] == []
        assert second["memory_parts_missing"] == (["marks"] if lose else [])
        problems = [error for error in reference.second_problems(row) if "work kept whole" not in error]  # small WORK
        assert problems == (["the second start: memory parts not whole in the start: marks; Nano would lose them"]
                            if lose else [])


def test_a_refusal_for_anything_but_its_size_measures_nothing():
    """r6 (Astra r2): a provider that did not answer counted nothing: no start, first or second, is judged on it."""
    for row in ({"refused": "provider_unavailable", "W": None}, {"refused": "context_overflow", "W": 60_000},
                {"refused": "start_refused: MinimumViewUnfit", "refusal": {"estimated_input": 50_000, "reserve": 8_192,
                                                                           "window": 80_000, "deficit": 0}}):
        with pytest.raises(ValueError, match="refused for something other than its size"):
            reference.fit_problems(row)
    with pytest.raises(ValueError, match="other than its size: provider_unavailable"):
        reference.second_problems({"second": {"sent": 0, "refused": "provider_unavailable", "counts": [], "W": None}})


BAND = {"W": 62_126, "work": 0, "work_moved": True, "memory_parts_missing": [], "max_tokens": 17_874,
        "index_form": "whole", "reply_ceiling": 20_000,  # a quarter of the window, the local send's own ceiling
        "round": {"rescue_count": 71_371, "counts": [72_121, 62_126], "passes": ["task_input_by_source"], "sent": 1}}


def _profiles(overflow, band=BAND):
    """Substituted profile results (Astra r2's probe): every profile fits beside a 30 000-token frame; the start over
    its memory limit returns ``overflow``, the mark over it (r12) ``band``."""
    from ouroboros.memory_view_legacy import indented

    def grown(part, lines):
        text = reference.abracadabra(f"Nano {part}", lines)
        return len(indented(text) if part == "mark" else text) // 3

    def profile(label, counters, _text, _instruction, *, sizes, present=True, grow=False, again=False, dump=None):
        memory = 9_000 + (grown("identity", sizes["identity"]) + grown("mark", sizes["mark"]) if sizes else 0)
        row = {"F": 30_000, "memory": memory, "memory_outline": memory, "work": 15_058, "W": 30_000 + memory + 15_058,
               "index_form": "outline", "memory_parts_missing": [], "governance": 18_100, "max_tokens": 8_192}
        if again:
            row["second"] = {"sent": 1, "counts": [row["W"]], "cold_count": None, "W": row["W"], "work": 15_058,
                             "memory_parts_missing": [], "refused_first": False, "first_count": row["W"],
                             "max_tokens": 8_192}
        over = not again and not grow and label != "fresh" and not label.endswith("-probe")
        return {model: dict((band if "-mark-" in label else overflow) if over else row) for model in counters}

    return profile


@pytest.mark.parametrize("overflow,codes", [
    ({"refused": "context_overflow", "W": 73_396}, (0, 1)),
    ({"refused": "start_refused: MinimumViewUnfit", "refusal": {"estimated_input": 75_701, "reserve": 8_192,
                                                                "window": 80_000, "deficit": 3_893}}, (0, 1)),
    ({"refused": "provider_unavailable", "W": None}, (2, 2)),  # Astra r2: 0 and 1, the codes of a working lane
    ({"refused": "context_overflow", "W": 60_000}, (2, 2)),  # the word without the numbers that show it
    ({"W": 61_487, "work": 0, "work_moved": True, "memory_parts_missing": [], "max_tokens": 18_513,
      "index_form": "whole"}, (0, 1)),  # r11
    ({"W": 61_487, "work": 0, "work_moved": True, "memory_parts_missing": [], "max_tokens": 18_513,
      "index_form": "outline"}, (0, 1)),  # its view outlined the index, and the wire carries that outline
    # r15 (Astra r14): the index's summaries replaced on the wire, its addresses and the source kept, exit 0 on 1774c1fb
    ({"W": 63_442, "work": 0, "work_moved": True, "memory_parts_missing": [], "max_tokens": 16_558,
      "index_form": "cut"}, (1, 1)),
    ({"W": 70_000, "work": 15_058, "memory_parts_missing": [], "index_form": "outline", "max_tokens": 10_000},
     (1, 0)),  # it fit
    # r12 (Astra, Grok, Opus, Neon r11): any other sent request is the lane's failure, never a seen overflow
    ({"W": 70_000, "work": 15_058, "memory_parts_missing": ["marks"], "index_form": "outline", "max_tokens": 10_000},
     (1, 1)),
    ({"W": 67_369, "work": 15_096, "memory_parts_missing": ["identity"], "index_form": "outline",
      "max_tokens": 12_631}, (1, 1)),
    ({"W": 61_487, "work": 0, "work_moved": True, "memory_parts_missing": ["identity"], "max_tokens": 18_513,
      "index_form": "whole"}, (1, 1)),
    ({"W": 61_487, "work": 0, "work_moved": False, "memory_parts_missing": [], "max_tokens": 18_513,
      "index_form": "whole"}, (1, 1)),  # gone, no source read back
    ({"W": 75_000, "work": 15_058, "memory_parts_missing": [], "index_form": "outline", "max_tokens": 8_192},
     (1, 1)),  # over the floor
    # r13 (Astra r12): a moved work's send keeps the reply floor too, its input W + R and the reply it asks
    ({"W": 61_487, "work": 0, "work_moved": True, "memory_parts_missing": [], "max_tokens": 64, "index_form": "whole"},
     (1, 1)),
    ({"W": 74_510, "work": 0, "work_moved": True, "memory_parts_missing": [], "max_tokens": 5_490,
      "index_form": "whole"}, (1, 1)),
])
def test_an_overflow_is_confirmed_by_a_refusal_for_its_size_or_its_moved_work(monkeypatch, tmp_path, capsys, overflow,
                                                                              codes):
    """(г) r6, r11: memory over M(W) passes the ordinary run refused for its size, by its numbers, or with its work moved
    to a source, and fails the negative control the same way; a start that fits fails the ordinary run; a refusal for
    anything else measured nothing: exit 2 in both."""
    monkeypatch.setattr(reference, "MODELS", {"qwen35": reference.MODELS["qwen35"]})
    monkeypatch.setattr(reference, "read_pin", lambda *_args, **_kwargs: b"")
    monkeypatch.setattr(reference, "reference_counter", lambda _assets, _bos: (None, lambda text: len(text) // 3))
    monkeypatch.setattr(reference, "reference_instruction", lambda raw: raw)
    monkeypatch.setattr(reference, "working_text", lambda _counters, _floor: "work")
    monkeypatch.setattr(reference, "run_profile", _profiles(overflow))
    for mode, code in zip(([], ["--negative-control", "overflow"]), codes):
        monkeypatch.setattr("sys.argv", ["nano_reference_capacity.py", "--cache", str(tmp_path), *mode])
        result, err = reference.main(), capsys.readouterr().err
        assert result == code, err
        assert code != 2 or f"other than its size: {overflow['refused']}" in err
        assert (code, mode) != (1, []) or "the lane cannot see an overflow" in err


@pytest.mark.parametrize("band,problems", [
    (BAND, 0),
    ({"refused": "context_overflow", "W": 72_113, "round": {"rescue_count": 71_346, "counts": [72_113], "sent": 0,
      "passes": ["context_reclaim_emergency"] * 4}}, 1),  # r11: nothing sent
    ({**BAND, "round": {**BAND["round"], "rescue_count": 71_928, "counts": [62_651], "passes": []}}, 1),  # at the plan
    ({**BAND, "memory_parts_missing": ["marks"]}, 1),
    ({**BAND, "work_moved": False}, 1),  # gone from the request, no source read back
    ({"W": 71_573, "work": 15_096, "memory_parts_missing": [], "index_form": "outline", "max_tokens": 8_427,
      "round": {"rescue_count": 70_810, "counts": [71_573], "passes": [], "sent": 1}}, 1),  # it fit: not in the band
    ({**BAND, "max_tokens": 64}, 1),  # r13 (Astra r12): under the reply floor
    # r13 (Opus A1 r12): r12 sent the pointer in the minimum view, the index in its outline, 8 192 asked
    ({**BAND, "W": 57_378, "max_tokens": 8_192, "index_form": "outline",
      "round": {**BAND["round"], "counts": [72_121, 57_378]}}, 1),
    ({**BAND, "max_tokens": 8_192}, 1),  # the reply held at the floor while the view leaves more
    ({**BAND, "index_form": "outline"}, 1),  # the index cut where the window has the room
    ({**BAND, "index_form": "cut"}, 1),  # r14 (Astra r13): its summaries replaced on the wire, its addresses kept
    # r14 (Opus r13, N2): a route's reply ceiling below the room the window leaves is no failure
    ({**BAND, "W": 55_000, "max_tokens": 20_000, "round": {**BAND["round"], "counts": [72_121, 55_000]}}, 0),
    ({**BAND, "max_tokens": 80_000 - BAND["W"] + 1}, 1),  # past the window
    # r15 (Astra r14): the room the view leaves, all of it up to the route's ceiling; 8 193 passed on 1774c1fb
    ({**BAND, "max_tokens": 8_193}, 1),
    ({**BAND, "max_tokens": 17_000}, 1),
    ({**BAND, "reply_ceiling": 10_000, "max_tokens": 10_000}, 0),  # a lower ceiling the route sets
    ({**BAND, "reply_ceiling": 10_000}, 1),  # past it
    ({**BAND, "reply_ceiling": None}, 1),  # no ceiling read: the room cannot be pinned
])
def test_the_band_profile_sees_the_work_move_at_the_send(monkeypatch, tmp_path, capsys, band, problems):
    """(е) r12: the mark BAND_MARGIN over its M(W) is admitted whole by the plan's exact count and refused by its send
    with the round's own lines; only its work moved to a verified source there, memory whole, passes the lane."""
    assert len(reference.band_problems(dict(band), 220, "qwen35")) == problems
    monkeypatch.setattr(reference, "MODELS", {"qwen35": reference.MODELS["qwen35"]})
    monkeypatch.setattr(reference, "read_pin", lambda *_args, **_kwargs: b"")
    monkeypatch.setattr(reference, "reference_counter", lambda _assets, _bos: (None, lambda text: len(text) // 3))
    monkeypatch.setattr(reference, "reference_instruction", lambda raw: raw)
    monkeypatch.setattr(reference, "working_text", lambda _counters, _floor: "work")
    monkeypatch.setattr(reference, "run_profile", _profiles({"refused": "context_overflow", "W": 73_396}, band))
    monkeypatch.setattr("sys.argv", ["nano_reference_capacity.py", "--cache", str(tmp_path)])
    result, err = reference.main(), capsys.readouterr().err
    assert result == problems and (not problems or "band/qwen35" in err), err


def test_a_moved_works_index_is_whole_only_where_its_full_text_was_sent(tmp_path, monkeypatch):
    """r14 (Astra r13): a moved work's index form was the builder's word, so a send whose index summaries were replaced
    at the same size, every address kept, passed the band as whole (exit 0). It is read on the wire now: the captured
    index's full text in the sent system row or the local notice is whole, its outline an outline, anything else cut."""
    from types import SimpleNamespace

    from ouroboros.context_input_selection import task_input_pointer

    start = _start(False, monkeypatch, sizes=reference.mature_sizes(12))  # 48 notes, each with its summary
    count, tokens = _counter([])["fixture"]
    prepared, whole = start["prepared"]["fixture"], start["plan"].user_content_json
    pointer = json.loads(task_input_pointer(SimpleNamespace(drive_root=tmp_path), {"id": start["task_id"]}, whole))
    rows = copy.deepcopy(prepared["messages"])
    [task] = [row for row in rows if row["role"] == "user" and json.loads(whole) in row["content"]]
    task["content"] = task["content"].replace(json.loads(whole), pointer)  # the work moved to its exact source
    start["drive"] = tmp_path

    def decomposed(rows):
        start["prepared"]["fixture"] = {**prepared, "messages": rows, "input_tokens": count(rows, prepared["tools"])}
        return reference.decompose(count, tokens, start, "fixture", WORK)

    row = decomposed(rows)
    assert row["work_moved"] and row["index_form"] == "whole" and row["memory_parts_missing"] == []
    assert row["reply_ceiling"] == prepared["reply_ceiling"] == 20_000  # r15: the ceiling its reply rule was asked
    summary = reference.abracadabra("Nano summary 00", 2).replace("\n", " ")
    [holder] = [row for row in rows[:2] if summary in row["content"]]
    holder["content"] = holder["content"].replace(summary, "z" * len(summary))  # its address stays
    cut = decomposed(rows)
    assert cut["work_moved"] and cut["index_form"] == "cut" and cut["memory_parts_missing"] == []  # 149ecf9f: whole
    assert any("neither whole nor as its outline" in error for error in reference.fit_problems(cut))


def test_moved_work_is_a_source_the_lane_reads_back(tmp_path):
    """r12 (Astra r11, 2): a request without the work moved it only when its exact input pointer names a source that
    reads back the start's whole input with the work in it; the work merely missing is no moved work."""
    from types import SimpleNamespace

    from ouroboros.context_input_selection import task_input_pointer

    whole = json.dumps("Work: " + WORK)
    pointer = json.loads(task_input_pointer(SimpleNamespace(drive_root=tmp_path), {"id": "nano-reference"}, whole))
    start = {"drive": tmp_path, "task_id": "nano-reference", "plan": SimpleNamespace(user_content_json=whole)}
    rows = [{"role": "system", "content": "Frame."}, {"role": "user", "content": pointer}]
    source = reference.work_source(rows, start, WORK)
    assert source and source["bytes"] == len(whole.encode())
    opened = [rows[0], {"role": "user", "content": f"[SYSTEM NOTICE]\nHost context.\n[END SYSTEM NOTICE]\n\n{pointer}"}]
    assert reference.work_source(opened, start, WORK) == source  # #4571: the local notice opens the task's own row
    assert reference.work_source([rows[0], {"role": "user", "content": "Work: a summary."}], start, WORK) is None
    other = {**start, "plan": SimpleNamespace(user_content_json=json.dumps("Another input."))}
    assert reference.work_source(rows, other, WORK) is None  # its source holds another input
    [error] = reference.fit_problems({"W": 60_000, "work": 0, "work_moved": False, "memory_parts_missing": [],
                                      "max_tokens": 20_000})
    assert "the work is missing from the sent request" in error


def test_the_report_tells_a_cold_count_from_the_rescue_count(monkeypatch):
    """r12 (Astra r11, 4): a warm route's one plan count is its refused minimum view's, reported as the rescue count,
    never as a cold count; the total stays in plan_counts. Here a dense recorded density stands in for a warm route."""
    from ouroboros import context_fit

    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_args, **_kwargs: 5.0)
    row = reference.run_profile("wiring-rescue", _counter([]), WORK, FIXTURE_SKILL, sizes={}, present=False)["fixture"]
    rounds = row["round"]
    assert rounds["cold_count"] is None and rounds["rescue_count"] and rounds["plan_counts"] == 1
    assert rounds["sent"] == 1 and row["work"] > 0  # the count admitted the view: the work went whole
