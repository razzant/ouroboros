"""The Nano capacity lane's instrument, without tokenizer wheels or a model (the lane itself runs in context-gate)."""
import copy
import json
import runpy
from pathlib import Path

import pytest

REFERENCE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/nano_reference_capacity.py"))
FIXTURE_SKILL = """---
name: anti-slop
description: Fixture description.
version: 0.2.1
type: instruction
always_in_context: true
when_to_use: Fixture trigger.
---

Fixture instruction body.
"""


def test_the_limits_are_the_owner_and_council_numbers():
    """M(W) = W - 8192 - max(15000, ceil(3W/16)) - F - X (council 28.11) and Anton's 20 000 / 15 000 at 80 000."""
    limit, floor = REFERENCE["memory_limit"], REFERENCE["work_floor"]
    assert [floor(w) for w in (65_536, 80_000, 128_000, 262_144)] == [15_000, 15_000, 24_000, 49_152]
    assert [limit(w, 36_808) for w in (65_536, 80_000, 128_000, 262_144)] == [5_536, 20_000, 59_000, 167_992]
    assert limit(80_000, 36_808, extra=500) == 19_500
    assert REFERENCE["FRAME_LIMIT"] == 36_808 and REFERENCE["REPLY_FLOOR"] == 8_192
    assert REFERENCE["GOVERNANCE_LIMIT"] == {"qwen35": 18_871, "gemma4": 19_264}


def test_span_ablation_removes_exactly_one_span_from_one_cell():
    rows = [{"role": "system", "content": "Head.\n\nMemory span.\n\nTail."},
            {"role": "user", "content": "Before\nWork item.\nAfter", "name": "owner"}]
    original = copy.deepcopy(rows)
    ablated, index = REFERENCE["remove_span"](rows, "Work item.", role="user")
    assert rows == original and index == 1
    assert ablated == [original[0], {**original[1], "content": "Before\n\nAfter"}]
    memoryless, _ = REFERENCE["remove_span"](rows, "Memory span.", role="system", index=0)
    assert memoryless[0]["content"] == "Head.\n\nTail."


@pytest.mark.parametrize("rows", [
    [{"role": "user", "content": "The full work is available at a reader."}],
    [{"role": "system", "content": "Work item."}, {"role": "user", "content": "Work item."}],
    [{"role": "user", "content": "Work item.\nWork item."}],
    [{"role": "assistant", "content": "Work item."}],
])
def test_span_ablation_refuses_pointers_duplicates_or_another_author(rows):
    with pytest.raises(ValueError, match="whole user span"):
        REFERENCE["remove_span"](rows, "Work item.", role="user")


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
])
def test_a_start_fits_only_with_whole_work_its_reply_floor_and_the_outline_at_the_limit(overrides, expected):
    errors = REFERENCE["fit_problems"](_row(**overrides), outline_required=True)
    assert len(errors) == len(expected) and all(word in error for word, error in zip(expected, errors))


@pytest.mark.parametrize("model,governance,frame,expected", [
    ("qwen35", 18_871, 36_808 - 0, 0),
    ("qwen35", 18_872, 34_800, 1),  # one token over the allowance: SYSTEM or BIBLE grew past it
    ("qwen35", 18_100, 36_808 - 771 + 1, 1),  # the unspent allowance still has to fit the frame budget
    ("gemma4", 19_264, 34_800, 0),
    ("gemma4", 19_265, 34_800, 1),
])
def test_the_ratchet_names_the_lost_guarantee(model, governance, frame, expected):
    errors = REFERENCE["frame_problems"](_row(governance=governance, F=frame), model)
    assert len(errors) == expected
    assert all("Nano" in error and "20000" in error for error in errors)


def test_gibberish_is_deterministic_mixed_and_grows_by_prefix():
    text = REFERENCE["abracadabra"]("Nano identity", 9)
    assert text == REFERENCE["abracadabra"]("Nano identity", 9)
    assert REFERENCE["abracadabra"]("Nano identity", 12).startswith(text + "\n")
    lines = text.splitlines()
    assert len(lines) == 9 and all(any("а" <= ch <= "я" for ch in line) for line in lines[0::3])
    assert all(line.isascii() for line in lines[1::3]) and [json.loads(line)["id"] for line in lines[2::3]]


@pytest.mark.parametrize("present", [False, True])
def test_the_instrument_counts_the_planners_own_start(present):
    """A controlled counter checks the wiring on the real capture and planner; no claim about either HF tokenizer."""
    from ouroboros.contracts.skill_manifest import parse_skill_manifest_text

    instruction = REFERENCE["instruction_skill"](parse_skill_manifest_text(FIXTURE_SKILL))
    seen = []

    def count(messages, tools):
        seen.append(len(messages))
        return len(json.dumps([messages, tools], ensure_ascii=False)) // 3

    def tokens(text):
        return len(text) // 3

    work = "Controlled work item.\n" * 40
    row = REFERENCE["run_profile"]("wiring", {"fixture": (count, tokens)}, work, instruction, sizes={},
                                   present=present)["fixture"]
    assert not row.get("refused") and seen
    assert row["work"] > 0 and row["memory"] > 0 and row["F"] > 0 and row["index_form"] == "whole"
    assert set(row["governance_parts"]) == set(REFERENCE["GOVERNANCE_PARTS"])
    assert abs(row["W"] - (row["F"] + row["memory"] + row["work"])) < 64  # the ablations add back up to the whole
    assert {"identity", "scratchpad", "knowledge_index", "owner_rules"} <= set(row["memory_part_tokens"])
    mature = REFERENCE["run_profile"]("wiring-mature", {"fixture": (count, tokens)}, work, instruction,
                                      sizes=REFERENCE["mature_sizes"](12), present=present)["fixture"]
    assert set(REFERENCE["MEMORY_PARTS"]) == set(mature["memory_part_tokens"])
    assert mature["memory"] > row["memory"] and mature["memory_outline"] <= mature["memory"]
