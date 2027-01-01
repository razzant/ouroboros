"""Tests for prompt cache layout and determinism."""

import dataclasses
import pathlib
import tempfile

import pytest

from tests._work_life import (CX, MARKED_LOOKBACK, OPUS, OPUS_NAMED, REPLY_ALLOWANCE, WHOLE_REQUESTS, Life, Place, breaches,
                              run_life)
from tests.test_llm_claudexor import setup as gateway_fixture
from tests.test_model_wait import live_wait as wait_fixture
from tests.test_subscription_main_wait import main_call as main_fixture

setup, live_wait, main_call = gateway_fixture, wait_fixture, main_fixture  # the fixtures a work's life runs on


def _make_env_and_memory(tmpdir: pathlib.Path):
    from ouroboros.agent import Env
    from ouroboros.memory import Memory

    repo_dir = tmpdir / "repo"
    drive_root = tmpdir / "drive"
    repo_dir.mkdir(parents=True, exist_ok=True)
    drive_root.mkdir(parents=True, exist_ok=True)
    for subdir in ["drive/state", "drive/memory", "drive/memory/knowledge", "drive/logs", "repo/docs", "repo/prompts"]:
        (tmpdir / subdir).mkdir(parents=True, exist_ok=True)
    (repo_dir / "prompts" / "SYSTEM.md").write_text("You are Ouroboros.", encoding="utf-8")
    (repo_dir / "BIBLE.md").write_text("# Principle 0: Agency", encoding="utf-8")
    (repo_dir / "docs" / "ARCHITECTURE.md").write_text("# Ouroboros v1.2.3 — Architecture", encoding="utf-8")
    (repo_dir / "docs" / "DEVELOPMENT.md").write_text("# DEVELOPMENT.md", encoding="utf-8")
    (repo_dir / "README.md").write_text("version-1.2.3", encoding="utf-8")
    (repo_dir / "docs" / "CHECKLISTS.md").write_text("## Change Review Checklist", encoding="utf-8")
    (drive_root / "state" / "state.json").write_text('{"spent_usd": 0}', encoding="utf-8")
    (drive_root / "memory" / "scratchpad.md").write_text("scratch", encoding="utf-8")
    (drive_root / "memory" / "identity.md").write_text("identity", encoding="utf-8")
    env = Env(repo_dir=repo_dir, drive_root=drive_root)
    memory = Memory(drive_root=drive_root, repo_dir=repo_dir)
    return env, memory


# The stable blocks before the changing tail C: A' (system, BIBLE, the resident Body Map), D (the whole handbook) only
# for a task whose contract requires it, then B (identity and story). Both shapes keep the count and marker laws.
_REQUIRES_HANDBOOK = {"task_contract": {"context_requires_development": True}}


@pytest.mark.parametrize("required", [False, True], ids=["without_handbook", "with_required_handbook"])
def test_build_llm_messages_marks_every_stable_block_before_the_changing_tail(required):
    from ouroboros.context import build_llm_messages

    tmpdir = pathlib.Path(tempfile.mkdtemp())
    env, memory = _make_env_and_memory(tmpdir)
    task = {"id": "t1", "type": "task", "text": "hi", **(_REQUIRES_HANDBOOK if required else {})}
    messages, _ = build_llm_messages(env=env, memory=memory, task=task)
    system_msg = messages[0]
    assert system_msg["role"] == "system"
    assert isinstance(system_msg["content"], list)
    stable, dynamic = system_msg["content"][:-1], system_msg["content"][-1]
    assert all(block["cache_control"] == {"type": "ephemeral"} and block["text"].strip() for block in stable)
    assert "cache_control" not in dynamic
    assert len(stable) == (3 if required else 2), [block["text"][:60] for block in stable]
    assert stable[0]["text"].startswith("You are Ouroboros.")
    assert "`docs/DEVELOPMENT.md`" in stable[0]["text"]  # A' carries the resident Map, which names the handbook's address
    handbook = [block for block in system_msg["content"] if "## DEVELOPMENT.md\n" in block["text"]]
    assert handbook == ([stable[1]] if required else []), [block["text"][:60] for block in handbook]
    if required:
        assert stable[1]["text"].startswith("## DEVELOPMENT.md\n")
    assert "## My story" in stable[-1]["text"]
    from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY

    assert system_msg[STABLE_PREFIX_BLOCKS_KEY] == len(stable)


@pytest.mark.parametrize("required", [False, True], ids=["without_handbook", "with_required_handbook"])
def test_a_held_head_changes_c_before_the_assignment_and_keeps_a_prime_d_and_b(required, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import context, knowledge
    from ouroboros.context_fit import seal_task_transcript
    from ouroboros.llm import LLMClient
    from ouroboros.llm_claudexor import _request
    from ouroboros.llm_messages import SHARED_HEAD_KEY

    env, memory = _make_env_and_memory(tmp_path)
    monkeypatch.setattr(context, "utc_now_iso", lambda: "2026-11-18T20:00:00Z")
    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_kw: "")
    monkeypatch.setattr(context, "_record_memory_view", lambda *_a, **_kw: {})
    monkeypatch.setattr("ouroboros.context_runtime_facts.disk_view", lambda *_a, **_kw: {})
    # The queue's dated observation is process-wide: its age must not differ between the two builds compared here.
    monkeypatch.setattr(context, "_queue_context_fact", lambda _task: {"note": "Queue observation unavailable."})
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    evidence = SimpleNamespace(route_fp="held-cache", status="asserted", stale=False, window_tokens=1_000_000)
    task = {"id": "cache-held", "type": "task", "chat_id": 1, "text": "Newest owner words for the cache test.",
            **(_REQUIRES_HANDBOOK if required else {})}
    stable = 3 if required else 2  # A', D (only for a task that requires the handbook), B; then C
    heading, head = "## Held knowledge notes", "One fact from the held head."
    tools = [{"type": "function", "function": {"name": "read_fixture", "parameters": {"type": "object"}}}]

    def build():
        messages, _ = context.build_llm_messages(env, memory, task, tool_schemas=tools,
            route_resolver=lambda *_a, **_kw: ({"model": "fixture", "provider": "test"}, evidence))
        seal_task_transcript(messages)
        return messages

    address = knowledge.resolve_knowledge_address(env.drive_root, "work-note", "global")
    held_source = "---\ntype: note\nclaims: ['room:1']\n---\n" + head
    original = knowledge.write_knowledge_note(address, held_source)
    assert original.ok
    before = build()
    adopted = knowledge.write_knowledge_note(address, held_source, writer="turn",
                                             expected_revision=original.current.revision)
    assert adopted.ok and adopted.current.revision == original.current.revision
    after = build()
    old_blocks, new_blocks = before[0]["content"], after[0]["content"]
    assert len(old_blocks) == len(new_blocks) == stable + 1
    assert old_blocks[:stable] == new_blocks[:stable] and before[1:] == after[1:]
    assert any(block["text"].startswith("## DEVELOPMENT.md\n") for block in new_blocks[:stable]) is required
    assert [isinstance(block.get("cache_control"), dict) for block in new_blocks] == [True] * stable + [False], [
        (sorted(block), block["text"][:40]) for block in new_blocks]
    assert heading not in old_blocks[-1]["text"]
    assert new_blocks[-1]["text"].count(head) == 1
    assert new_blocks[-1]["text"].partition(heading)[0] == old_blocks[-1]["text"] + "\n\n"

    client = LLMClient(api_key="unused")

    def marked_wire(rows):
        target = {"provider": "openrouter", "resolved_model": "anthropic/claude-fable-5",
                  "supports_openrouter_extensions": True}
        payload = client._build_remote_kwargs(target, rows, "high", 512, "auto", None, tools, skip_capability_fetch=True)
        client._normalize_payload_cache_ttl(target, payload)
        return payload

    old_wire, new_wire = [marked_wire(rows) for rows in (before, after)]
    old_system, new_system = [wire["messages"][0]["content"] for wire in (old_wire, new_wire)]
    # On the marked wire C is the last system block; B may stand split at its shared head when a breakpoint slot is
    # spare (without D), its bytes unchanged. A' and D end at their own markers, B at one, and none of it moves.
    wire_stable = len(new_system) - 1
    assert len(old_system) == len(new_system) and wire_stable >= stable
    assert old_system[:wire_stable] == new_system[:wire_stable]
    assert "".join(block["text"] for block in new_system[stable - 1:wire_stable]) == new_blocks[stable - 1]["text"]
    assert all("cache_control" in block for block in [*new_system[:stable - 1], new_system[wire_stable - 1]])
    assert heading not in old_system[-1]["text"] and head in new_system[-1]["text"]
    assert LLMClient._payload_cache_breakpoints(new_wire)[-1]["text"] == task["text"]

    old_items, new_items = [_request({"source": "codex", "resolved_model": "gpt-6"}, rows, tools, {})["messages"]
                            for rows in (before, after)]
    # An item-end cache takes B as its declared shared head and my story, two items holding its bytes between them.
    lead = stable + (SHARED_HEAD_KEY in new_blocks[stable - 1])
    assert old_items[:lead] == new_items[:lead] and all(row["role"] == "system" for row in new_items[:lead])
    assert "".join(row["content"][0]["text"] for row in new_items[stable - 1:lead]) == new_blocks[stable - 1]["text"]
    assert heading not in str(old_items[lead]) and head in str(new_items[lead])
    assert old_items[lead + 1:] == new_items[lead + 1:] and new_items[lead + 1]["content"] == task["text"]


def test_build_llm_messages_repartitions_stable_vs_dynamic_sections():
    from ouroboros.context import build_llm_messages

    tmpdir = pathlib.Path(tempfile.mkdtemp())
    env, memory = _make_env_and_memory(tmpdir)
    (tmpdir / "drive" / "memory" / "dialogue_blocks.json").write_text(
        '[{"content": "dialogue"}]',
        encoding="utf-8",
    )
    (tmpdir / "drive" / "memory" / "registry.md").write_text(
        "### source-a\n- **path:** memory/registry.md\n- **updated:** 2026-04-13T10:00:00+00:00\n- **gaps:** none\n",
        encoding="utf-8",
    )
    (tmpdir / "drive" / "memory" / "deep_review.md").write_text("deep review", encoding="utf-8")
    (tmpdir / "drive" / "memory" / "knowledge" / "index-full.md").write_text("kb", encoding="utf-8")
    (tmpdir / "drive" / "memory" / "knowledge" / "patterns.md").write_text("patterns", encoding="utf-8")

    messages, _ = build_llm_messages(env=env, memory=memory, task={"id": "t2", "type": "task", "text": "hi"})
    stable_text = messages[0]["content"][-2]["text"]
    dynamic_text = messages[0]["content"][-1]["text"]

    # Block B: identity, the deep review and my story; knowledge leads C, where its
    # many daily edits never cost the cached story.
    assert "## Identity" in stable_text
    assert "## My story" in stable_text
    assert "## Last Deep Self-Review" in stable_text
    for knowledge in ("## Shared understanding", "## Knowledge base"):
        assert knowledge in dynamic_text and knowledge not in stable_text, knowledge
    # The former register is an ordinary note: its body rides in neither block.
    assert "Pattern Register" not in dynamic_text and "Pattern Register" not in stable_text
    assert "## Scratchpad" not in stable_text
    assert "## Memory Registry" not in stable_text

    assert "## Scratchpad" in dynamic_text
    assert "## This room (Main [chat_id=1])" in dynamic_text and "## My story" not in dynamic_text
    for gone in ("## Dialogue History", "## Dialogue Summary", "## Recent chat"):
        assert gone not in stable_text and gone not in dynamic_text, gone
    assert "## Memory Registry (what I know / don't know)" in dynamic_text
    assert "## Memory Registry\n\n" not in dynamic_text
    assert "## Memory Registry (what I know / don't know)" not in stable_text
    assert "## Last Deep Self-Review" not in dynamic_text


def test_sanitize_chat_completion_tools_sorts_by_name():
    from ouroboros.llm import LLMClient

    tools = [
        {"type": "function", "function": {"name": "zeta_tool", "description": "z", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "alpha_tool", "description": "a", "parameters": {"type": "object", "properties": {}}}},
    ]

    sanitized = LLMClient._sanitize_chat_completion_tools(tools)
    assert [tool["function"]["name"] for tool in sanitized] == ["alpha_tool", "zeta_tool"]


def test_sanitize_chat_completion_tools_deduplicates_before_sorting():
    from ouroboros.llm import LLMClient

    tools = [
        {"type": "function", "function": {"name": "beta_tool", "description": "first", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "alpha_tool", "description": "alpha", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "beta_tool", "description": "second", "parameters": {"type": "object", "properties": {}}}},
    ]

    sanitized = LLMClient._sanitize_chat_completion_tools(tools)
    assert [tool["function"]["name"] for tool in sanitized] == ["alpha_tool", "beta_tool"]
    assert sanitized[1]["function"]["description"] == "first"


def test_sanitize_chat_completion_tools_drops_provider_invalid_names():
    from ouroboros.llm import LLMClient

    tools = [
        {"type": "function", "function": {"name": "ext.weather.fetch", "description": "bad", "parameters": {}}},
        {"type": "function", "function": {"name": "ext_9_r_weather_fetch", "description": "ok", "parameters": {}}},
    ]

    sanitized = LLMClient._sanitize_chat_completion_tools(tools)
    assert [tool["function"]["name"] for tool in sanitized] == ["ext_9_r_weather_fetch"]


def test_sanitize_chat_completion_tools_drops_overlong_names():
    from ouroboros.llm import LLMClient

    tools = [
        {"type": "function", "function": {"name": "a" * 65, "description": "bad", "parameters": {}}},
        {"type": "function", "function": {"name": "a" * 64, "description": "ok", "parameters": {}}},
    ]

    sanitized = LLMClient._sanitize_chat_completion_tools(tools)
    assert [tool["function"]["name"] for tool in sanitized] == ["a" * 64]


def test_finalized_payload_marks_last_sorted_tool_for_cache(monkeypatch):
    """v6.77.0: the marker is placed once, by the send-time payload finalizer (the two
    per-builder copies are gone), still on the LAST tool of the deterministic sort.
    Pinned under the explicit 'default' global TTL — the global-override stamping has
    its own goldens in test_review_prompt_caching.py."""
    from ouroboros.llm import LLMClient

    monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "default")
    client = LLMClient()
    target = client._resolve_remote_target("anthropic/claude-sonnet-4.6")
    kwargs = client._build_remote_kwargs(
        target,
        [{"role": "user", "content": "hi"}],
        "high",
        512,
        "auto",
        None,
        [
            {"type": "function", "function": {"name": "zeta_tool", "description": "z", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "alpha_tool", "description": "a", "parameters": {"type": "object", "properties": {}}}},
        ],
    )
    assert all("cache_control" not in tool for tool in kwargs["tools"])

    assert client._normalize_payload_cache_ttl(target, kwargs) == "default"

    assert [tool["function"]["name"] for tool in kwargs["tools"]] == ["alpha_tool", "zeta_tool"]
    assert "cache_control" not in kwargs["tools"][0]
    assert kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral"}


def test_attempt_request_carries_the_payloads_applied_cache_ttl():
    """G3-5: the reservation must price the cache-write tier of the exact
    candidate payload being sent — the applied wire TTL rides AttemptRequest so
    usage_accounting._reservation_cost never re-invents a second TTL authority."""
    from ouroboros.llm import _attempt_request

    target = {
        "provider": "anthropic",
        "resolved_model": "anthropic/claude-test",
        "usage_model": "anthropic/claude-test",
    }
    marker = {"type": "ephemeral", "ttl": "5m"}
    payload = {
        "model": "anthropic/claude-test",
        "max_tokens": 128,
        "messages": [{
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": marker}],
        }],
    }
    assert _attempt_request(target, payload).prompt_cache_ttl == "5m"
    marker["ttl"] = "1h"
    assert _attempt_request(target, payload).prompt_cache_ttl == "1h"
    del marker["ttl"]  # bare marker = provider default tier
    assert _attempt_request(target, payload).prompt_cache_ttl == "default"
    del payload["messages"][0]["content"][0]["cache_control"]
    # Marker-free physical candidates carry no invented applied TTL. Monetary
    # admission separately retains its conservative base-tier reservation.
    assert _attempt_request(target, payload).prompt_cache_ttl == ""


def test_build_memory_sections_partition_modes():
    from ouroboros.context import build_memory_sections

    tmpdir = pathlib.Path(tempfile.mkdtemp())
    env, memory = _make_env_and_memory(tmpdir)
    (tmpdir / "drive" / "memory" / "dialogue_blocks.json").write_text(
        '[{"content": "dialogue"}]',
        encoding="utf-8",
    )
    (tmpdir / "drive" / "memory" / "registry.md").write_text(
        "### source-a\n- **path:** memory/registry.md\n- **updated:** 2026-04-13T10:00:00+00:00\n- **gaps:** none\n",
        encoding="utf-8",
    )

    stable = build_memory_sections(memory, partition="stable")
    volatile = build_memory_sections(memory, partition="volatile")
    all_sections = build_memory_sections(memory, partition="all")
    registry = __import__("ouroboros.context", fromlist=["_build_registry_section"])._build_registry_section(env)

    assert any(section.startswith("## Identity") for section in stable)
    assert not any(section.startswith("## Scratchpad") for section in stable)
    assert any(section.startswith("## Scratchpad") for section in volatile)
    # The retold dialogue is the memory view's (``## My story``), never a memory section.
    assert not any(section.startswith(("## Dialogue Summary", "## Dialogue History", "## Legacy Dialogue"))
                   for section in [*stable, *volatile, *all_sections])
    assert not any(section.startswith("## Memory Registry") for section in volatile)
    assert registry.startswith("## Memory Registry (what I know / don't know)")
    assert any(section.startswith("## Identity") for section in all_sections)
    assert any(section.startswith("## Scratchpad") for section in all_sections)


def test_llm_round_event_exposes_cache_hit_rate(tmp_path):
    from ouroboros.loop_llm_call import call_llm_with_retry

    class _CacheReportingLLM:
        def chat(self, **kwargs):
            return {"content": "ok"}, {
                "provider": "openrouter",
                "resolved_model": "anthropic/claude-sonnet-4.6",
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "cached_tokens": 750,
                "cache_write_tokens": 0,
                "prompt_cache_ttl": "default",
                "cost": 1.23,
            }

    usage = {}
    msg, cost = call_llm_with_retry(
        _CacheReportingLLM(),
        [{"role": "user", "content": "hi"}],
        "anthropic/claude-sonnet-4.6",
        None,
        "medium",
        1,
        tmp_path,
        "task-cache",
        1,
        None,
        usage,
        "task",
        False,
    )

    assert msg == {"content": "ok"}
    assert cost == 1.23
    lines = [line for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    llm_round = next(__import__("json").loads(line) for line in lines if __import__("json").loads(line).get("type") == "llm_round")
    assert llm_round["cache_hit_rate"] == 0.75
    assert llm_round["prompt_cache_ttl"] == "default"


def test_llm_round_event_records_cache_facts_with_gap_and_no_cold_restart_verdict(tmp_path):
    """W3 telemetry: each round records its provider-reported cache share and the gap
    since the previous successful round, the datum that separates a TTL expiry from a
    prefix rewrite. No verdict is derived from them (a Codex route reports no cache
    writes, so "cold restart" never fired there) and no dollar accumulator."""
    import json

    from ouroboros.loop_llm_call import call_llm_with_retry

    class _LLM:
        def __init__(self, cached, written):
            self.cached, self.written = cached, written

        def chat(self, **kwargs):
            return {"content": "ok"}, {
                "provider": "openrouter",
                "resolved_model": "anthropic/claude-sonnet-4.6",
                "prompt_tokens": 1000,
                "completion_tokens": 10,
                "cached_tokens": self.cached,
                "cache_write_tokens": self.written,
                "prompt_cache_ttl": "1h",
                "cost": 0.1,
            }

    usage = {}

    def _round(llm, round_idx):
        call_llm_with_retry(
            llm, [{"role": "user", "content": "hi"}], "anthropic/claude-sonnet-4.6",
            None, "medium", 1, tmp_path, "task-cold", round_idx, None, usage, "task", False,
        )

    _round(_LLM(900, 50), 1)
    _round(_LLM(0, 950), 2)

    rounds = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("type") == "llm_round"
    ]
    assert [r["round"] for r in rounds] == [1, 2]
    first, second = rounds
    assert (first["cache_hit_rate"], second["cache_hit_rate"]) == (0.9, 0.0)
    assert "cache_cold_restart" not in first and "cache_cold_restart" not in second
    assert first["gap_since_prev_round_sec"] is None
    assert isinstance(second["gap_since_prev_round_sec"], float)
    assert second["gap_since_prev_round_sec"] >= 0.0
    # The applied TTL fact is recorded for the wait-tool disclosure to read.
    assert usage["_last_prompt_cache_ttl"] == "1h"
    assert "cache_cold_restart_cost_usd" not in usage


def test_llm_round_event_zero_prompt_tokens_reports_zero_hit_rate(tmp_path):
    from ouroboros.loop_llm_call import call_llm_with_retry

    class _ZeroPromptLLM:
        def chat(self, **kwargs):
            return {"content": "ok"}, {
                "provider": "openrouter",
                "resolved_model": "anthropic/claude-sonnet-4.6",
                "prompt_tokens": 0,
                "completion_tokens": 10,
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "cost": 0.0,
            }

    usage = {}
    call_llm_with_retry(
        _ZeroPromptLLM(),
        [{"role": "user", "content": "hi"}],
        "anthropic/claude-sonnet-4.6",
        None,
        "medium",
        1,
        tmp_path,
        "task-cache-zero",
        1,
        None,
        usage,
        "task",
        False,
    )

    lines = [line for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    llm_round = next(__import__("json").loads(line) for line in lines if __import__("json").loads(line).get("type") == "llm_round")
    assert llm_round["cache_hit_rate"] == 0.0


def test_cache_ttl_seconds_units_conversion():
    """cache_ttl_seconds converts a RECORDED applied TTL to a wall-clock horizon for
    the NAMED tiers only. 'default' records that a BARE marker went out — no tier —
    so it yields no horizon, exactly like empty/unknown."""
    from ouroboros.llm import cache_ttl_seconds

    assert cache_ttl_seconds("5m") == 300
    assert cache_ttl_seconds("1h") == 3600
    assert cache_ttl_seconds("default") is None
    assert cache_ttl_seconds("") is None
    assert cache_ttl_seconds(None) is None
    assert cache_ttl_seconds("24h") is None
    assert cache_ttl_seconds(" 1H ") == 3600


def test_bare_marker_never_yields_an_invented_horizon():
    """The 'second TTL truth' guard: the finalizer reports 'default' for ANY payload
    with markers — including routes it never normalizes, where a 5-minute horizon was
    never established. A bare marker must therefore keep every reader silent."""
    from ouroboros.llm import LLMClient, _route_normalizes_cache_breakpoints, cache_ttl_seconds

    client = LLMClient.__new__(LLMClient)
    gemini = {
        "provider": "openrouter",
        "resolved_model": "google/gemini-3.6-flash",
        "supports_openrouter_extensions": True,
    }
    payload = {
        "messages": [{"role": "system", "content": [
            {"type": "text", "text": "governance", "cache_control": {"type": "ephemeral"}},
        ]}],
        "tools": [],
    }
    # Gemini keeps BARE markers (its explicit cache documents no ttl field) and is
    # never normalized — yet the applied-TTL report is still "default".
    assert _route_normalizes_cache_breakpoints(gemini) is False
    assert client._normalize_payload_cache_ttl(gemini, payload) == "default"
    assert cache_ttl_seconds("default") is None


def test_in_slot_task_waits_report_their_duration_not_cache_state(tmp_path, monkeypatch):
    """Tool results measure their waits even past a recorded request TTL; neither owns response age."""
    import json
    from types import SimpleNamespace

    from ouroboros.task_results import STATUS_COMPLETED, write_task_result
    from ouroboros.tools import control_task_results as control_mod

    write_task_result(tmp_path, "child42", STATUS_COMPLETED, result="done")

    def _instant_wait(*args, **kwargs):
        return {"all_terminal": True, "elapsed_sec": 720.0, "tasks": {}}

    monkeypatch.setattr(control_mod, "wait_for_effective_tasks", _instant_wait)
    ctx = SimpleNamespace(
        drive_root=tmp_path,
        _accumulated_usage={"_last_prompt_cache_ttl": "5m"},
    )
    out = control_mod._wait_for_task(ctx, "child42", timeout_sec=0)
    assert "Task wait completed after 720.0s." in out
    assert "cache horizon" not in out and "last model response" not in out

    batch = json.loads(control_mod._wait_for_tasks(ctx, ["child42"], timeout_sec=0))
    assert batch["elapsed_sec"] == 720.0 and "cache_horizon_note" not in batch


def test_wait_clamps_bound_the_requested_window_independent_of_cache():
    """The old cache warning is gone; the two tool windows still have their own ceilings."""
    from types import SimpleNamespace

    from ouroboros.tools import control_task_results as control_mod

    def _clamp(ceiling):
        # The one window ladder both task waits use, probed without a deadline.
        window = control_mod._wait_window(SimpleNamespace(), 10**9, clamp=ceiling, minimum=0, margin=30)
        assert window == (ceiling, "ceiling")
        return window[0]

    ceilings = {
        "wait_task": _clamp(control_mod._WAIT_TASK_CLAMP_SEC),
        "wait_tasks": _clamp(control_mod._WAIT_TASKS_CLAMP_SEC),
    }
    assert ceilings == {"wait_task": 3600, "wait_tasks": 7200}


# --- a work's cache life --------------------------------------------------------------------------------------------
#
# The law (DEVELOPMENT 06): in Main's loop a work's start (tools, system row) is written only where the answering place
# holds no copy, or at a restore; a view narrowed for the window asks a wall's slack of memory detail (DEVELOPMENT 04:
# rebinds re-cut no fitting sent view); a start its route still holds changes only by physics or the mind's own
# act. Each life below runs one work end to end on the production producers (tests/_work_life.py) and names, per
# answered request, the product's own class of what it did to its route's start and the place that answered it.
# Beside the sequence every life holds the clauses of three mechanisms, each in both its directions: P4, a start write
# that narrowed the view for its window (a wall's pass, a bind onto a place that admits less than the request held)
# leaves one eighth of the stated window free under the line its requests go out at (the place measures it within
# half an eighth, the host sizes by its own estimate), while a restore of a view its window held takes nothing on
# the guess that the work will reach its wall, an account rotation of one string keeps its start and a return finds
# its start held. In the tight numberless life, the transport retry and the first smaller send preserve the Map as
# actually sent, full unleaded memory, already readable short forms and room addresses, and the latest whole read
# (#4321); the next ordinary narrowing still owes the same numeric room.
# P3, nothing is refused before sending while the input leaves 8,192 of the stated window (nano's own reserve), unless
# the product recorded a refusal of the total kind for the route; a part the mind read comes back whole while the
# request with it whole would still go out, and a view under way is kept by that same line (a work inside the reply
# reservation rotates accounts and survives a restore in its mode); a place's refusal, in whatever words, or its cut
# reply teaches the host once; P5, the install's own queue refuses nothing and moves nothing, tells the work's feed that its send waits in
# line and states the time on the mind's next facts line, while a real failure still walks the chain; and a start
# change always names the seam that made it (raised here, outside the observer's own handlers).

_A, _B = Place("a", CX, "account-a"), Place("b", CX, "account-b")  # one Codex model, two engine accounts, 300k each
_OP = Place("opus", OPUS, density=1.4, marked=True)  # the same request counts about 1.4 times larger than on Codex
_NAMED = Place("named", OPUS_NAMED, density=1.4, marked=True)  # a second direct key of the same model: its own cache
_P50, _P90, _WIDE = 38_000, 130_000, 60_000  # characters of one read: about 9,500, 32,600 and 15,000 tokens
_ON_A = r"first_request@a( append@a)+"
_WALLS = r"( system_changed@a( append@a)*)"


def _a(**changes):
    return Place(**{"name": "a", "model": CX, "account": "account-a", **changes})


# name: (the life, the answered sequence as "class@place" tokens, the detail a class must name, refusals it may meet)
WORK_LIVES = {
    "ordinary": (Life(places=(_A, _B), fallbacks=("b",), reads=(8_000,) * 3), _ON_A, {}, 0),
    "a_start_at_unknown_density": (Life(places=(_a(window=340_000, density=1.15),), reads=(8_000,) * 3), _ON_A, {}, 0),
    # Three parts go in whole, the fourth meets the admitted line: a wall there, an eighth freed, and once more.
    "growth_to_the_wall": (Life(places=(_A,), reads=(_P90,) * 5), _ON_A + _WALLS + "{1,2}", {}, 0),
    # An API route names its number; Claudexor passes no provider sentence on, so its refusals carry none.
    "a_total_that_refuses_with_its_number": (
        Life(places=(Place("opus", OPUS, density=1.4, marked=True, kind="total"),), primary="opus", reads=(_WIDE,) * 5),
        r"first_request@opus( append@opus)*( system_changed@opus( append@opus)*)+", {}, 1),
    # The product records it as an input cap at its own size (context_window.record_refusal): it must still learn once.
    "a_total_that_refuses_without_a_number": (Life(places=(_a(kind="total_unnumbered"),), reads=(_P90,) * 5),
                                              _ON_A + _WALLS + "+", {}, 1),
    # P3's named gap: a route that cuts the reply never refuses; one cut reply may teach it, more may not.
    "a_total_that_cuts_the_reply": (Life(places=(_a(kind="cut"),), reads=(_P90,) * 5), _ON_A + _WALLS + "*", {}, 0),
    "an_input_refusal_at_the_stated_number": (
        Life(places=(Place("opus", OPUS, density=1.4, dense=4.2, marked=True),), primary="opus",
             reads=(200_000,) + (_P50,) * 4, dense=(0,)),
        r"first_request@opus( append@opus)*( (system_changed|history_rewritten)@opus( append@opus)*)+", {}, 1),
    # A server that validates input plus max_tokens says so in its own sentence (vLLM's): it is that total's refusal,
    # learned once, and no reason to leave the model although a fallback is configured.
    "a_total_refused_in_a_servers_own_words": (
        Life(places=(Place("opus", OPUS, density=1.4, marked=True, kind="total_worded"), _A), primary="opus",
             fallbacks=("a",), reads=(_WIDE,) * 5),
        r"first_request@opus( append@opus)*( (system_changed|history_rewritten)@opus( append@opus)*)+", {}, 1),
    # A server words the same refusal as a size it will not take and names no number: the request went out inside the
    # reply reservation of the total it states, so the refusal is that total's answer, learned in one round (the
    # transport first repeats a 400 it cannot read without the reasoning replay: ``reasoning_strip_retry_allowed``).
    # Keep that wall on the third read, not the second: the second part has slightly less repeated padding
    # so ordinary growth in the production schema envelope does not turn its arrival into a different scenario.
    "a_total_refused_as_a_size_with_no_number": (
        Life(places=(Place("opus", OPUS, density=1.4, marked=True, kind="total_as_a_size"), _A), primary="opus",
             fallbacks=("a",), reads=(_WIDE, 62_000, 110_000, 130_000, _WIDE)),
        r"first_request@opus( append@opus)*( (system_changed|history_rewritten)@opus( append@opus)*)+", {}, 2),
    # The same server, and a part far denser than the host counts: the first pass's smaller request is refused in the
    # same words. It is still that total's refusal, so the next pass runs and the work stays on its model.
    "a_total_refused_as_a_size_twice_in_one_round": (
        Life(places=(Place("opus", OPUS, density=1.4, dense=4.2, marked=True, kind="total_as_a_size"), _A),
             primary="opus", fallbacks=("a",), reads=(_WIDE, 180_000, _P50), dense=(1,)),
        r"first_request@opus( append@opus)*( (system_changed|history_rewritten)@opus( append@opus)*)+", {}, 4),
    "an_account_rotation_of_one_model": (Life(places=(_A, _B), reads=(8_000,) * 4, rotate=3, pinned=False),
                                         _ON_A + r"( append@b)+", {}, 0),
    # The work has grown past the stated window less the reply reserve; its requests still go out. The engine then
    # answers on another account: the view is kept, every part comes back whole, the mode holds.
    "a_rotation_inside_the_reply_reservation": (
        Life(places=(_A, _B), reads=(_P90, _P90) + (8_000,) * 3, rotate=4, pinned=False, keeps_mode=True),
        _ON_A + r"( append@b)+", {}, 0),
    "a_move_to_a_model_string_never_answered": (
        Life(places=(_A, Place("opus", OPUS, window=400_000, density=1.4, marked=True)), light="opus",
             reads=(_P50,) * 4, acts=((4, ("switch", OPUS)),)),
        _ON_A + r" entered_model@opus( append@opus)*", {"entered_model": CX}, 0),
    "a_move_to_another_direct_key_of_the_same_model": (
        Life(places=(_OP, _NAMED), primary="opus", light="named", reads=(_WIDE,) * 4,
             acts=((3, ("switch", OPUS_NAMED)),)),
        r"first_request@opus( append@opus)+ entered_model@named( append@named)*", {"entered_model": OPUS}, 0),
    "a_return": (Life(places=(_A, Place("opus", OPUS, window=600_000, density=1.4, marked=True)), light="opus",
                      reads=(8_000,) * 3, acts=((2, ("switch", OPUS)), (4, ("return",)))),
                 _ON_A + r" entered_model@opus( append@opus)+ returned_to_model@a( append@a)*",
                 {"entered_model": CX, "returned_to_model": OPUS}, 0),
    # The account that takes over admits less than the request holds: the view narrows, to the room line.
    # Calibrated for the standing 49-tool (52 with sessions) schema envelope.
    "a_real_outage": (Life(places=(_A, Place("b", CX, "account-b", window=165_000)), fallbacks=("b",),
                           reads=(8_000,) * 4, acts=((2, ("lost",)),)),
                      r"first_request@a system_changed@b( append@b)*", {}, 0),
    "a_full_queue_with_a_fallback": (Life(places=(_OP, _A), primary="opus", fallbacks=("a",), reads=(8_000,) * 3,
                                          queue=(3, 0.6)), r"first_request@opus( append@opus)+", {}, 0),
    "a_full_queue_without_a_fallback": (Life(places=(_OP,), primary="opus", reads=(8_000,) * 3, queue=(3, 0.6)),
                                        r"first_request@opus( append@opus)+", {}, 0),
    "a_restart": (Life(places=(_A,), reads=(_WIDE,) * 4, door=2), _ON_A + r" system_changed@a( append@a)*", {}, 0),
    "an_update": (Life(places=(_A,), reads=(_WIDE,) * 4, door=2, update=True), _ON_A + r" tools_changed@a( append@a)*",
                  {}, 0),
    "a_restore_that_fits_with_room": (Life(places=(_a(window=400_000),), reads=(8_000,) * 2, door=2),
                                      _ON_A + r" system_changed@a( append@a)*", {}, 0),
    # A door while the work sits inside the reply reservation: the restore reads the line its requests went out at.
    "a_restore_inside_the_reply_reservation": (
        Life(places=(_A,), reads=(_P90, _P90) + (8_000,) * 2, door=3, keeps_mode=True),
        _ON_A + r" system_changed@a( append@a)*", {}, 0),
    # A door, and a move to a key that never answered this work, while it sits inside its last eighth: the window holds
    # the view, so nothing is taken from it (the owner, 30 Sep 2026: nothing is removed on a guess) and the mode holds.
    "a_restore_inside_the_last_eighth": (
        Life(places=(_A,), reads=(_P90, _P90, _WIDE, 8_000), door=3, keeps_mode=True),
        _ON_A + r" system_changed@a( append@a)*", {}, 0),
    "a_move_inside_the_last_eighth": (  # both keys count as the host's cold estimate of the family does: the view fits
        Life(places=(Place("opus", OPUS, window=1_000_000, density=4 / 2.7, marked=True),
                     Place("named", OPUS_NAMED, window=1_000_000, density=4 / 2.7, marked=True)), primary="opus",
             light="named", reads=(200_000,) * 7 + (8_000,) * 2, memory=1.0, acts=((8, ("switch", OPUS_NAMED)),),
             keeps_mode=True),
        r"first_request@opus( append@opus)+ entered_model@named( append@named)*", {"entered_model": OPUS}, 0),
    # A return there finds its start held.
    "a_return_inside_the_last_eighth": (
        Life(places=(_A, Place("opus", OPUS, window=600_000, density=1.4, marked=True)), light="opus",
             reads=(_P90, _P90, _WIDE, 2_000, 2_000), acts=((4, ("switch", OPUS)), (5, ("return",))), keeps_mode=True),
        _ON_A + r" entered_model@opus( append@opus)* returned_to_model@a( append@a)*",
        {"entered_model": CX, "returned_to_model": OPUS}, 0),
    "the_mind_folds": (Life(places=(_A,), reads=(_WIDE,) * 3, acts=((3, ("fold",)),)),
                       _ON_A + r" history_rewritten@a( append@a)*", {"history_rewritten": "compaction"}, 0),
    # The owner's Nano: its start carries the reader's path while its schemas lack memory_read, nothing else moves it.
    "an_owners_nano": (Life(places=(_A,), reads=(8_000,) * 3, mode="nano", keeps_mode=True), _ON_A, {}, 0),
    "the_mind_folds_in_an_owners_nano": (  # parts the size Nano's own targets deliver whole
        Life(places=(_A,), reads=(8_000,) * 3, acts=((3, ("fold",)),), mode="nano", keeps_mode=True),
        _ON_A + r" history_rewritten@a( append@a)*", {"history_rewritten": "compaction"}, 0),
    "a_200k_window_with_a_small_memory": (Life(places=(_a(window=200_000),), reads=(30_000,) * 4, memory=0.25),
                                          _ON_A + _WALLS + "?", {}, 0),
    "a_second_work_on_the_same_key": (Life(places=(Place("opus", OPUS, window=240_000, density=1.4, marked=True),),
                                           primary="opus", reads=(8_000,), second=True),
                                      r"first_request@opus( append@opus)+", {}, 0),
}


# A life whose name is a path: the provider's refusal is met on the primary and every answer stays there, so a tip to
# the fallback fails here by name, not only through the sequence pattern.
_NAMED_PATHS = {"a_total_refused_as_a_size_with_no_number": "opus"}


def _chaptered_map(repo):
    """Give only the protected retry life a real Map whose parts can omit the chapter's opening."""
    chapter = repo / "docs/architecture/01-retry.md"
    chapter.parent.mkdir()
    opening = "The first retry keeps the work and its known sources in view. "
    chapter.write_text("# Request recovery\n\n" + opening * 10 + "\n", encoding="utf-8")
    (repo / "docs/ARCHITECTURE.md").write_text(
        "# Architecture\n\nThis book maps the running work.\n\n## Chapters\n\n"
        "- [Request recovery](architecture/01-retry.md)\n", encoding="utf-8")


@pytest.mark.parametrize("send", (2, 3), ids=("transport", "first-smaller"))
def test_numberless_retry_oracle_preserves_visible_short_records(send):
    from tests._work_life import _check_numberless_memory, _numberless_wire

    note = "note note-here-0 by root on 2026-09-02: Where this room stands.; memory_read(node_id='note-here-0')"
    part = "- Main; 2026-08-09 00:00 → 2026-08-09 10:00; part; memory_read(node_id='page-000')"
    opening = part + " (record opening, no lead)\n  Page 0. The floor walk prices each form."
    sources = ({"note-here-0": "Where this room stands.", "page-000": "Page 0. The floor walk prices each form."}, {}, set())

    def wire(text):
        return _numberless_wire([("system", {"text": f"## Body map\n\n{text}"})], (("full", "## Body map"),), sources, ())

    for visible, changed in (
        (note, "1 notes not yet sealed; ids: note-here-0 (memory_read(node_id=…))"),
        (part, part.replace("page-000", "page-999")),
        (opening, opening.replace("prices each form", "uses the shortest form")),
    ):
        before, after = wire(visible), wire(changed)
        assert before["whole"] == after["whole"] == set()
        _check_numberless_memory(before, wire(visible), send)
        with pytest.raises(AssertionError, match="lost readable memory"):
            _check_numberless_memory(before, after, send)


@pytest.mark.parametrize("send", (2, 3), ids=("transport", "first-smaller"))
def test_numberless_retry_oracle_protects_only_already_visible_room_readers(send):
    from tests._work_life import _check_numberless_memory, _numberless_wire

    reader = "memory_read(room_id='2000', rows=true)"
    whole = f"### Project room 2000\nopen in that room; {reader}"
    short = ("- Project room 2000; last activity 2026-08-30 05:00; "
             f"1 room where a person or I spoke, 0 other; 0 tasks; {reader}")
    count = "228 conversations by count: 228 rooms; 684 rows."

    def wire(text):
        return _numberless_wire([("system", {"text": f"## Body map\n\n## Other conversations\n\n{text}"})],
                                (("full", "## Body map"),), ({}, {}, {"2000"}), ())

    _check_numberless_memory(wire(whole), wire(short), send)
    _check_numberless_memory(wire(count), wire(count), send)
    with pytest.raises(AssertionError, match="lost other-room readers.*2000"):
        _check_numberless_memory(wire(short), wire(count), send)


def test_numberless_retry_oracle_requires_the_same_complete_map():
    from tests._work_life import _check_numberless_memory, _numberless_wire

    full = "## Body map\n\nChapter and opening"
    parts = "## Body map (parts and addresses)\n\nChapter\n\nReader of its full text"
    def wire(text):
        return _numberless_wire([("system", {"text": text})], (("full", full), ("parts", parts)), ({}, {}, set()), ())

    baseline = wire(parts)
    _check_numberless_memory(baseline, baseline, 1)
    for changed in (full, parts[:-1], "", parts + "\n" + full):
        with pytest.raises(AssertionError, match="changed or lost Body Map"):
            _check_numberless_memory(baseline, wire(changed), 2)
    with pytest.raises(AssertionError, match="first refusal"):
        _check_numberless_memory(wire(""), wire(""), 1)


class LifeBreach(AssertionError):
    """A life broke the law where a ``WORK_LIFE_GAPS`` row excuses it. Any other failure is a real one."""


# Known breaches (strict: the row goes when its cause is gone), the pattern of tests/_turn_law.py: the one clause a
# gap excuses ("" for the row's own closing check) and why. Any other breach of the row is a real failure.
WORK_LIFE_GAPS = {
    "a_total_that_cuts_the_reply": ("P3 cut reply", (
        "A route that enforces its total by cutting the reply refuses nothing, so the favourable reading has no "
        "refusal to learn from and keeps sending requests inside the reply reservation (replies stay at least the "
        "reply floor of 8,192). No such route is known: of 184,622 settled requests with a stated window on the "
        "maintainer's install (28.10-13.11) no reply ended at its window. Remover: razzant/ouroboros#3314 (an "
        "output-limit finish at the stated total counts as the total's own refusal).")),
}


def _work_life_gap(name):
    gap = WORK_LIFE_GAPS.get(name)
    return (pytest.mark.xfail(strict=True, raises=LifeBreach, reason=gap[1]),) if gap else ()


@pytest.mark.parametrize("name", [pytest.param(name, marks=_work_life_gap(name)) for name in WORK_LIVES])
def test_a_works_life_writes_its_start_only_at_its_entries(name, main_call, monkeypatch, tmp_path):
    """The life table: each work's start is written at its entries and nowhere else, with the room its route gives;
    the clauses and their mechanisms are listed above the table; a breach names every clause it broke."""
    life, sequence, details, refusals = WORK_LIVES[name]
    record = run_life(life, main_call, monkeypatch, tmp_path,
                      chaptered_map=_chaptered_map if name in _NAMED_PATHS else None)
    found = breaches(record, {place.name: place for place in life.places}, sequence=sequence, details=details,
                     refusals=refusals, queued=bool(life.queue), mode=life.mode if life.keeps_mode else "",
                     protected_numberless=_NAMED_PATHS.get(name, ""))
    excused = WORK_LIFE_GAPS.get(name, ("", ""))[0]
    if excused and record["text"] and found and all(line.startswith(excused) for line in found):
        raise LifeBreach(f"{name}:\n" + "\n".join(found))
    assert record["text"] and not found, f"{name}:\n" + "\n".join(found)
    if name == "a_total_refused_as_a_size_twice_in_one_round":  # the second pass answers it; the work's view is never replaced
        assert "context_view_renewed" not in {event.get("checkpoint_kind") for event in record["events"]}
    if name in _NAMED_PATHS:
        primary, log = _NAMED_PATHS[name], record["log"]
        refused = [entry for entry in log if entry["kind"] == "refused"]
        assert [(entry["round"], entry["place"]) for entry in refused] == [(4, primary), (4, primary)], (name, refused)
        assert sum(row.get("kind") == "total" for row in record["windows"]) == 1
        assert {entry["place"] for entry in log if entry["kind"] == "answered"} == {primary}, (name, log)
    if life.second:  # both stories narrowed, each its own way: the tool array, A', B's head and C's opening are shared
        second = record["second"]
        assert all(second["narrowed"]), f"{name}: the row needs two narrowed stories, got {second['narrowed']}"
        assert second["common"] == 4, (f"{name}: the second work read {second['read']} of {second['tokens']} tokens "
                                       f"({second['common']} of {second['elements']} elements) from the first work's start")


def test_a_page_read_into_an_almost_full_window_is_not_emptied_before_the_narrowing_frees_the_room(
        main_call, monkeypatch, tmp_path):
    """#6596: a long work reads a file while its window is almost full. Whatever this batch shows, the caller's next
    send has no room and is refused, and the pre-send narrowing runs and frees the room. So the read is not cut to
    the window that stands now — cutting it would only lose its text — it keeps its text and the receipt names the
    recovery that follows."""
    life = dataclasses.replace(WORK_LIVES["a_total_refused_as_a_size_with_no_number"][0],
                               reads=(60_000, 62_000, 110_000, 97_500, 60_000))
    record = run_life(life, main_call, monkeypatch, tmp_path, chaptered_map=_chaptered_map)
    tool_msgs = [m for m in record["world"].ctx.messages if m.get("role") == "tool"]
    assert tool_msgs, "the work read nothing"
    last = str(tool_msgs[-1].get("content") or "")
    assert "RESULT_VIEW_JSON=" not in last, "the read into the almost-full window was cut away"
    assert len(last) > 10_000, "the read into the almost-full window was emptied"


@pytest.mark.parametrize("rule", [MARKED_LOOKBACK, WHOLE_REQUESTS])
def test_consecutive_full_folds_and_a_restore_read_what_their_cache_rule_holds(rule, main_call, monkeypatch, tmp_path):
    """Test 2 of the C07 consilium, under each named cache rule, the clock row production sends read like any row: a
    full fold whose own call follows its note leaves the request sent after it standing, so the request after the
    next full fold reads that whole earlier request (on marked prefixes: its marked end lies within the lookback),
    not only the start. Every row before the first answer stands, the start's untyped host row (the capability
    omission notice) included, so the request after the first fold reads the whole first request. A restore reads
    what its rewritten start leaves: the leading system group, or the marked stable part."""
    place = (Place("opus", OPUS, density=1.4, marked=True, rule=rule) if rule == MARKED_LOOKBACK else _a(rule=rule))
    life = Life(places=(place,), primary=place.name, reads=(_WIDE,) * 8,
                acts=((3, ("fold",)), (5, ("fold",)), (7, ("fold",))), door=10)
    record = run_life(life, main_call, monkeypatch, tmp_path)
    answered = [entry for entry in record["log"] if entry["kind"] == "answered"]
    after = [entry for before, entry in zip(answered, answered[1:]) if before["action"] == "fold"]
    assert [entry["n"] for entry in after] == [4, 7, 10], [(entry["n"], entry["action"]) for entry in answered]
    held, reading = after[1], after[2]  # the request after the second fold, and the one after the third
    marked_end = sum(held["sizes"][:max(held["marks"]) + 1]) if held["marks"] else 0
    assert reading["read"] >= (held["tokens"] if rule == WHOLE_REQUESTS else marked_end) > held["start_tokens"], (
        held, reading)
    if rule == WHOLE_REQUESTS:  # each whole earlier answered request, its clock row included
        assert [entry["read"] for entry in after] == [answered[0]["tokens"], after[0]["tokens"], held["tokens"]]
    restore, before = answered[11], answered[10]
    # The marked stable part: the longest marked prefix of the start the request before it also ended a mark at.
    stable = max((sum(restore["sizes"][:k + 1]) for k in restore["marks"] if k < restore["start_elements"]
                  and k in before["marks"] and restore["digests"][:k + 1] == before["digests"][:k + 1]), default=0)
    assert restore["read"] == (restore["start_tokens"] if rule == WHOLE_REQUESTS else stable) > 0, (restore, stable)
    assert all(entry["clock"] for entry in [*after, restore])  # the clock row production sends is counted


_PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAIBAQAY3Y2wAAAAAElFTkSuQmCC"


@pytest.mark.parametrize("change", [None, "another_account", "a_caption_at_last", "an_hour_now"])
def test_a_refused_retry_without_room_marks_nothing_after_its_story(change, main_call, monkeypatch, tmp_path):
    """A round whose raised reply no longer fits beside its input is refused with the total's number and sent again at
    the reply reserve: the same view, with no room for another round. It keeps the shared start's marks, whose entries
    other works read, and one that ends its story, and marks neither its rows nor the end of its system part: an hour's
    entry would be written for one request, and reading the one its route's last request wrote would need proof of the
    account, the bytes after the wire's own retries and the tier it was written under (reviews r3, r4) — a key changed
    since, an image whose caption succeeds only now, five minutes then and an hour now."""
    from ouroboros import context_measurement, llm_helper_window
    from ouroboros.llm import LLMClient

    raised = []  # the reply a route whose maximum is proven may ask past the reserve (#4392)
    monkeypatch.setattr(context_measurement.MainFitMeasurement, "raised_reply_tokens",
                        property(lambda _fit: raised[-1] if raised else 0))
    monkeypatch.setattr(llm_helper_window, "main_wire_ceiling", lambda asked, *_proof, **_offer: asked)
    if change == "a_caption_at_last":
        monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "caption")
        monkeypatch.setenv("OUROBOROS_MODEL_VISION", "google/gemini-3.5-flash")

        def caption(*_args, **_kwargs):
            if not raised:
                raise RuntimeError("the caption's provider is busy")
            return "a grey pixel", {"cost": 0.0}
        monkeypatch.setattr(LLMClient, "vision_query", caption)

    def tighten(world):  # inside the third answered request: the next one is refused
        raised.append(150_000)
        places = world.provider.places
        places["opus"] = dataclasses.replace(places["opus"], bound=world.provider.log[-1]["tokens"] + REPLY_ALLOWANCE + 8_000)
        if change == "another_account":
            monkeypatch.setenv("OPENROUTER_API_KEY", "another-test-key")
        if change == "an_hour_now":
            monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "1h")

    if change == "an_hour_now":
        monkeypatch.setenv("OUROBOROS_PROMPT_CACHE_TTL", "5m")
    image = (("image_base64", _PIXEL), ("image_mime", "image/png")) if change == "a_caption_at_last" else ()
    record = run_life(Life(places=(Place("opus", OPUS, window=600_000, density=1.4, marked=True, kind="total"),),
                           primary="opus", reads=(4_000,) * 4, during=((3, tighten),), task=image),
                      main_call, monkeypatch, tmp_path)
    paid, refused, retry = record["log"][2:5]
    assert [entry["kind"] for entry in (paid, refused, retry)] == ["answered", "refused", "answered"], record["log"]
    start = paid["start_elements"]  # what the answered request before it marked: one row and the end of its system part
    assert len([mark for mark in paid["marks"] if mark >= start]) == 1 and start - 1 in paid["marks"]
    story = retry["start_elements"] - 2  # the block before the last of its system part
    assert [mark for mark in retry["marks"] if mark >= story] == [story] and [mark for mark in retry["marks"] if mark < story]


def test_a_refused_retrys_room_is_what_its_endpoint_just_said_not_only_its_routes_window(main_call, monkeypatch, tmp_path):
    """One endpoint of a route refuses an input smaller than one the route took before, so the route's window stands; yet
    what serves this round takes no more than it said (review r3). A retry sized to that limit has no room for another
    round there and buys no entry for its transcript: the next request is refused again and rewrites it."""
    def narrow(world):  # inside the fourth answered request, whose own input is above the limit the next one names
        world.provider.places["opus"] = dataclasses.replace(world.provider.places["opus"], bound=250_000)

    record = run_life(Life(places=(Place("opus", OPUS, window=400_000, density=1.4, marked=True),), primary="opus",
                           reads=(60_000,) * 4 + (100_000,), during=((4, narrow),)), main_call, monkeypatch, tmp_path)
    taken, refused, retry, later = record["log"][3:7]
    assert [entry["kind"] for entry in (taken, refused, retry, later)] == ["answered", "refused", "answered", "refused"]
    assert taken["tokens"] > 250_000 > retry["tokens"]
    story = retry["start_elements"] - 2  # the block before the last of its system part
    assert [mark for mark in retry["marks"] if mark >= story] == [story], retry["marks"]
