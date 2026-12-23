"""Gemini on OpenRouter: the stable system text closed by a completed turn, so the next work's first request is read
from the cache its predecessors filled.

Gemini's implicit cache serves another request only up to the end of a completed turn (a user row and the answer after
it): paid probes of 2026-12-23, recorded at ``llm_attempt.gemini_family_route``. The seams under test:

* ``llm_attempt.gemini_family_route``: which routes take the closed copy.
* ``llm_openai_compatible.project_route_system`` → ``llm_messages.close_declared_system_prefix``: the copy, its
  ``wire_layout`` fact, and every shape it leaves alone.
* ``_build_remote_kwargs``: the session key reads the work's own rows, never the host's constant one.
* ``context_assembly_trace``, ``llm_attempt._joined_turns`` and ``local_request_pages.note_sent_form``: the record of
  the insertion fact and of the host's rows, and its readers.
  (The child's owner words are pinned in ``tests/test_main_authored_context.py``, wrap-up parity in
  ``tests/test_wrapup_real_send_parity.py``.)
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import gemini_family_route
from ouroboros.llm_messages import (
    PREFIX_CLOSING_TURN, STABLE_HEAD_KEY, STABLE_PREFIX_BLOCKS_KEY, close_declared_system_prefix, local_notice,
)

HEAD, REST = "## Knowledge\n\nindex", "## This room\n\nrow 1\n\n## Clock\n\n12:00"
MARK = {"cache_control": {"type": "ephemeral"}}
LINE, DOT = (dict(turn) for turn in PREFIX_CLOSING_TURN)
OPENROUTER = {"OPENROUTER_API_KEY": "unused"}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})


def _work(task="look at the order", *, memory="my story", head=HEAD, rest=REST, declared=2):
    """A Main request as its builder hands it over: governance, memory, the changing block with its declared head."""
    changing = {"type": "text", "text": f"{head}\n\n{rest}" if head else rest}
    if head:
        changing[STABLE_HEAD_KEY] = {"chars": len(head)}
    system = {"role": "system", "content": [{"type": "text", "text": "governance", **MARK}, {"type": "text", "text": memory, **MARK}, changing]}
    if declared:
        system[STABLE_PREFIX_BLOCKS_KEY] = declared
    return [system, {"role": "user", "content": task}]


def _build(monkeypatch, messages, model="google/gemini-4-hydrogen", env=OPENROUTER, **options):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    client = LLMClient(api_key="unused")
    target = client._resolve_remote_target(model)
    return target, client._build_remote_kwargs(target, messages, "high", 512, "auto", None, None, skip_capability_fetch=True, **options)


@pytest.mark.parametrize("model", ["google/gemini-4-hydrogen", "~google/gemini-pro-latest", "google/gemini-helium",
                                   "google/gemini-3.8-flash", "google/gemini-4-neon:online"])
def test_every_gemini_route_of_openrouter_closes_the_stable_system_text_with_a_completed_turn(monkeypatch, model):
    """The declared blocks and the changing block's head stay in the one system message with their marks, the host's
    line and dot end it, the rest follows verbatim in a notice of its own, and the task's row keeps its bytes."""
    messages = _work()
    before = copy.deepcopy(messages)
    target, kwargs = _build(monkeypatch, messages, model)

    assert messages == before, "the canonical transcript is never mutated"
    notice = local_notice(REST)
    assert kwargs["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "governance", **MARK}, {"type": "text", "text": "my story", **MARK},
                                       {"type": "text", "text": HEAD}]},
        LINE, DOT, {"role": "user", "content": notice}, {"role": "user", "content": "look at the order"}]
    assert target["wire_layout"] == {"closed_stable_prefix": True, "moved_blocks": 1, "notice": {
        "message": 3, "part": "alone", "chars": len(notice), "end": "[END SYSTEM NOTICE]"}}


@pytest.mark.parametrize("rolling", [False, True], ids=["unmarked", "with_the_rolling_mark"])
def test_another_works_first_request_repeats_the_first_ones_bytes_through_the_closing_turn(monkeypatch, rolling):
    """The property the copy exists for, with the transcript's rolling mark as Main seals it (its user rows then go as
    blocks) and without. A new event, clock or room record changes nothing before the notice; a memory or head that was
    written does. Without a declared head the whole changing block follows the turn."""
    one, two = _work(), _work("another event", rest="## This room\n\nrow 2\n\n## Clock\n\n12:07")
    for rows in (one, two) if rolling else ():
        rows[1].update(MARK)
    first, later = (_build(monkeypatch, rows)[1]["messages"] for rows in (one, two))
    assert later[:3] == first[:3] and later[3] != first[3]
    assert isinstance(first[1]["content"], list) is rolling and first[2] == DOT
    if rolling:
        assert first[4]["content"] == [{"type": "text", "text": "look at the order", **MARK}]
        return
    for changed in ({"memory": "my longer story"}, {"head": HEAD + "\nnew note"}):
        assert _build(monkeypatch, _work(**changed))[1]["messages"][0] != first[0]
    headless = _build(monkeypatch, _work(head=""))[1]["messages"]
    assert len(headless[0]["content"]) == 2 and headless[1:4] == [LINE, DOT, {"role": "user", "content": local_notice(REST)}]


def test_the_closing_turn_says_it_is_the_hosts_and_no_gateway_can_trim_its_mark():
    """An empty or blank answer is dropped on the way and closes nothing (probed: "", space, newline, no-break space);
    the line names both rows as the host's, and nothing in them changes from one request to the next."""
    assert [turn["role"] for turn in PREFIX_CLOSING_TURN] == ["user", "assistant"]
    assert DOT["content"] == DOT["content"].strip() != "" and DOT["content"].isprintable()
    assert LINE["content"].startswith("[SYSTEM NOTICE]\n") and "neither is dialogue" in LINE["content"]
    assert not any(char.isdigit() for char in LINE["content"])


def test_a_later_round_extends_the_first_byte_for_byte(monkeypatch):
    tail = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "file body"}]}]
    first, second = (_build(monkeypatch, rows)[1] for rows in (_work(), _work() + tail))
    assert second["messages"][:len(first["messages"])] == first["messages"] and len(second["messages"]) == len(first["messages"]) + 2
    assert second["extra_body"]["session_id"] == first["extra_body"]["session_id"]


def test_each_work_keeps_its_own_session(monkeypatch):
    """The key is hashed from the work's rows before the copy is made: read from the copy, whose first user row is the
    host's constant line, every work of one model and governance would share one sticky session."""
    one, two = (_build(monkeypatch, _work(task))[1]["extra_body"]["session_id"] for task in ("event 1", "event 2"))
    assert one != two
    assert one == LLMClient._openrouter_session_identity("google/gemini-4-hydrogen", _work("event 1"))
    pinned = _build(monkeypatch, _work("event 1"), cache_affinity="plan_review:t1")[1]["extra_body"]["session_id"]
    assert pinned == LLMClient._explicit_cache_affinity_identity("google/gemini-4-hydrogen", "plan_review:t1")


@pytest.mark.parametrize("model,env", [
    ("anthropic/claude-opus-5", OPENROUTER), ("openai/gpt-6-sol", OPENROUTER), ("x-ai/grok-4.7", OPENROUTER),
    ("google/gemma-4-27b-it", OPENROUTER),
    ("openai-compatible::google/gemini-4-hydrogen", {"OPENAI_COMPATIBLE_API_KEY": "unused", "OPENAI_COMPATIBLE_BASE_URL": "https://compat.invalid/v1"}),
])
def test_no_other_route_takes_the_closing_turn(monkeypatch, model, env):
    """The rule is the gateway's Gemini route, never a name a compatible server happens to serve."""
    target, kwargs = _build(monkeypatch, _work(), model, env)
    assert not gemini_family_route(target)
    assert LINE["content"] not in str(kwargs["messages"]) and not (target.get("wire_layout") or {}).get("closed_stable_prefix")


@pytest.mark.parametrize("shape", ["undeclared", "string_system", "second_leading_system", "blank_tail", "covers_every_block"])
def test_a_request_without_a_changing_part_to_move_is_sent_as_it_was(monkeypatch, shape):
    """Reviews, safety and light calls declare nothing; a declaration with nothing after it moves nothing."""
    messages = {"undeclared": _work(declared=0), "string_system": [{"role": "system", "content": "policy", STABLE_PREFIX_BLOCKS_KEY: 1}, _work()[1]],
                "second_leading_system": [_work()[0], {"role": "system", "content": "addendum"}, _work()[1]],
                "blank_tail": _work(head="", rest=" \n"), "covers_every_block": _work(declared=3)}[shape]
    plain = copy.deepcopy(messages)
    plain[0].pop(STABLE_PREFIX_BLOCKS_KEY, None)
    target, kwargs = _build(monkeypatch, messages)
    assert kwargs["messages"] == _build(monkeypatch, plain)[1]["messages"] and "wire_layout" not in target
    assert close_declared_system_prefix(messages) == (messages, 0, None)


def test_a_reused_target_keeps_no_closed_layout_on_another_route(monkeypatch):
    target, _kwargs = _build(monkeypatch, _work())
    assert target["wire_layout"]["closed_stable_prefix"]
    target.update(resolved_model="x-ai/grok-4.7", usage_model="x-ai/grok-4.7")
    LLMClient(api_key="unused")._build_remote_kwargs(target, _work(), "high", 512, "auto", None, None, skip_capability_fetch=True)
    assert "wire_layout" not in target


@pytest.mark.parametrize("task", [
    "My input", LINE["content"],  # a person may paste the host's own line
    [{"type": "text", "text": "My input"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}]])
def test_the_sealed_request_still_proves_the_changing_block_and_the_opening_input(monkeypatch, task):
    """By the insertion fact its sender stamped: the changing block is its head in the system message and its rest in the
    notice, joined by the blank line that stood between them; the task's row, untouched, carries its producer's note at
    its own place, even one that reads like the host's line. Without the fact the rest is located nowhere, and no row is
    the host's line or dot."""
    from ouroboros.llm_attempt import _joined_turns
    from ouroboros.context_assembly_trace import bind_contribution_input, digest, note_contribution, verified_contributions, verified_layout
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    canonical = _work(task)
    slot = SimpleNamespace()
    note_contribution(slot, canonical[1], "attachment_manifest", form="opening_input", observation={"manifest_items": 1})
    fit = PhysicalAttemptContext("owner_max", "max", "cold_estimate", "", "", None, None, False, False)
    fit = bind_contribution_input(fit, {"messages": canonical}, canonical, slot)
    target, kwargs = _build(monkeypatch, canonical)
    candidate, fact = {"messages": kwargs["messages"]}, target["wire_layout"]["notice"]
    witnesses = [{"source_kind": "system_block", "block": index, "role": role, "changing": index == 2, "groups": (), "groups_omitted": 0,
                  "carrier_chars": len(block["text"]), "carrier_sha256": digest(block["text"])}
                 for index, (block, role) in enumerate(zip(canonical[0]["content"], "ABC"))]

    located = verified_layout(candidate, witnesses, notice=fact)
    assert [block["status"] for block in located] == ["located"] * 3
    assert (located[2]["prepared_text"]["path"], located[2]["continued_text"]["path"]) == (
        "$.messages[0].content[2].text", "$.messages[3].content")
    span = located[2]["continued_text"]
    assert kwargs["messages"][3]["content"][span["start_char"]:span["end_char"]] == REST
    assert verified_layout(candidate, witnesses)[2]["status"] == "position_unverified"

    made = _joined_turns(target, kwargs, None)  # what the seal keeps beside the fact: the closing turn's two rows
    assert made == [1, 2]
    entries = verified_contributions(candidate, fit.contribution_input, notice=fact, joined=made)["entries"]
    note = next(row for row in entries if row["family"] == "attachment_manifest")
    assert (note["status"], note["path"]) == ("carrier_located", "$.messages[4]")
    assert not any(row.get("path") in ("$.messages[1]", "$.messages[2]") for row in entries)


def test_a_closed_cloud_copy_leaves_a_local_servers_turn_form_alone():
    """``note_sent_form`` remembers the turns a LOCAL server got as one notice, in a list of 64: a cloud copy's notice
    stands behind the closing turn, so it neither holds a turn's form nor pushes a local turn out."""
    from ouroboros import local_request_pages as pages

    def sent(message):
        pages.note_sent_form(SimpleNamespace(sealed_layout={"local_notice": {"message": message, "part": "alone"}},
                                             physical_context=SimpleNamespace(round_id=f"exec_gemini{message}:round:1", route_fp="r")))

    sent(3)
    assert "exec_gemini3|r" not in pages._ONE_NOTICE_TURNS
    sent(1)
    assert "exec_gemini1|r" in pages._ONE_NOTICE_TURNS
