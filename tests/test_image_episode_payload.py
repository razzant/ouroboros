"""Real image producers, eviction, and serialized Chat/Anthropic send candidates."""
from __future__ import annotations

import base64
import copy
import io
import json
import os

import pytest
from PIL import Image

from ouroboros.llm import LLMClient
from ouroboros.loop_messages import _evict_stale_image_blocks
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests.test_image_ordering_normalize import _assistant_toolcall
from tests.test_tool_result_delivery import _row
from ouroboros.loop_tool_execution import process_tool_results


def _wire(messages, provider):
    target = {"provider": provider, "resolved_model": "fixture-model", "supports_openrouter_extensions": False}
    payload = LLMClient()._build_remote_candidate(target, messages, "none", 1000, "auto", None, [])
    return json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _looked(tmp_path, monkeypatch, producer, *, answered=("c1", "c2")):
    """The history after one turn that called a viewing tool and a read, with the original's path. ``answered``: the
    calls whose results the batch step gets."""
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    repo = tmp_path / "repo"
    repo.mkdir()
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (20, 50, 100)).save(buffer, format="PNG")
    (repo / "image.png").write_bytes(buffer.getvalue())
    messages = [{"role": "system", "content": "Identity"}, {"role": "user", "content": "Inspect the image."}, {
        "role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": name, "arguments": "{}"}} for cid, name in (("c1", producer), ("c2", "read_file"))]}]
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path, task_id="image-reader", messages=messages)
    registry = ToolRegistry(repo_dir=repo, drive_root=tmp_path)
    registry.set_context(ctx)
    if producer == "view_image":
        registry.execute("view_image", {"path": str(repo / "image.png")})
    else:
        from ouroboros.tools.browser import _inject_native_screenshot
        assert _inject_native_screenshot(ctx, base64.b64encode(buffer.getvalue()).decode())
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]  # it came while the batch ran
    path = messages[-1]["content"][1]["_source_path"]
    process_tool_results([_row(cid, producer, f"result {cid}") for cid in answered], messages, {"tool_calls": []},
                         lambda *_a, **_k: None, registry)
    return messages, path


@pytest.mark.parametrize("producer", ["view_image", "browse_page"])
def test_a_turn_that_looked_at_a_picture_folds_with_it_and_the_source_names_the_original(tmp_path, monkeypatch, producer):
    """The picture stood between the call and its answers, so neither a fold nor a size pass could take that turn before
    the host had replaced the picture by a note. My human's own picture, delivered as their words, stays."""
    from types import SimpleNamespace

    from ouroboros.context_budget import OWNER_WORDS_KIND
    from ouroboros.context_compaction import context_units, unit_kind
    from ouroboros.loop_messages import _append_or_merge_user_content
    from ouroboros.tools.compact_context import _body_source, _inspect
    from tests._context_view_fold import _calls, _fold

    messages, path = _looked(tmp_path, monkeypatch, producer)
    assert [m["role"] for m in messages[2:]] == ["assistant", "tool", "tool", "user"]
    pixels = messages[-1]["content"][1]["image_url"]["url"]
    theirs = [{"type": "text", "text": "Look at mine."}, {**messages[-1]["content"][1], "image_url": {"url": "data:image/png;base64,TUlORQ=="}}]
    _append_or_merge_user_content(messages, theirs, kind=OWNER_WORDS_KIND)
    units = context_units(messages, scope="dialogue")
    assert [(unit_kind(messages, unit), unit.start, unit.end) for unit in units] == [("tool", 2, 4), ("user", 5, 5)]
    assert json.dumps(path)[1:-1] in units[1].source_text and pixels not in units[1].source_text  # JSON doubles a backslash
    caption = messages[5]["content"][0]["text"]
    assert _body_source(messages, units[1]) == f"user {caption}"
    view = {"messages": messages, "tool_schemas": [], "revision": "seen", "memory_facts": {}}
    listed = json.loads(_inspect(SimpleNamespace(), view, offset=0))["units"]
    assert [(row["kind"], row.get("pictures")) for row in listed if "unit_id" in row] == [("tool", None), ("user", [caption])]
    monkeypatch.setattr("ouroboros.transcript_prefix.unsent_in_previous_send", lambda *_a: True)
    joined = messages[:6]
    _append_or_merge_user_content(joined, "A letter that came with the answers.", slot=SimpleNamespace())
    assert joined[5] == messages[5] and len(joined) == 7  # later words never join the picture's row
    messages[5]["cache_control"] = {"type": "ephemeral"}  # a send marks its newest row
    assert len(context_units(messages, scope="dialogue")) == 2
    folded = _fold(tmp_path, monkeypatch, SimpleNamespace(active_context_mode="low"), messages, "fold", keep_last_n=0)
    assert not {"c1", "c2"} & _calls(folded) and pixels not in json.dumps(folded)
    assert [row["content"] for row in folded if row.get("_host_context_kind") == OWNER_WORDS_KIND] == [theirs]


def test_a_batch_without_all_its_answers_keeps_the_order_it_has(tmp_path, monkeypatch):
    messages, _path = _looked(tmp_path, monkeypatch, "view_image", answered=("c1",))
    assert [m["role"] for m in messages[2:]] == ["assistant", "user", "tool"]


@pytest.mark.parametrize(("provider", "producer"), [("openai", "view_image"), ("anthropic", "browser")])
def test_completed_episode_keeps_tool_before_image_after_real_eviction(tmp_path, monkeypatch, producer, provider,
                                                                     record_property):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    repo = tmp_path / "repo"
    repo.mkdir()
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (20, 50, 100)).save(buffer, format="PNG")
    source = repo / "image.png"
    source.write_bytes(buffer.getvalue())
    messages = [{"role": "user", "content": "Inspect the image."}, _assistant_toolcall()]
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path, task_id="image-reader", messages=messages)
    registry = ToolRegistry(repo_dir=repo, drive_root=tmp_path)
    registry.set_context(ctx)
    if producer == "view_image":
        result = registry.execute("view_image", {"path": str(source)})
        assert "attached as a local image" in result, result
    else:
        from ouroboros.tools.browser import _inject_native_screenshot
        result = _inject_native_screenshot(ctx, base64.b64encode(buffer.getvalue()).decode())
        assert result
    process_tool_results([_row("c1", "view_image", result)], messages, {"tool_calls": []},
                         lambda *_a, **_k: None, registry)
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "user"]  # as every send has them
    original = copy.deepcopy(messages)
    before = _wire(messages, provider)
    assert messages == original  # serializers never repair canonical history
    # An earlier history still holds the picture between the call and its answer; its send says the same.
    assert _wire([*original[:2], original[3], original[2]], provider) == before
    from ouroboros import vision_routing as vision
    usage = {}
    monkeypatch.setattr(vision, "image_route_key", lambda *_a, **_k: "fixture-route")
    for mode in ("caption", "off", "blind", "refusal"):
        monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline" if mode == "refusal" else
                           "auto" if mode == "blind" else mode)
        if mode == "refusal":
            digests = vision.query_image_digests([{"url": original[3]["content"][1]["image_url"]["url"]}])
            vision.record_image_refusal(usage, "fixture-model", digests,
                                        {"status": 400, "code": "image_rejected", "message": "fixture refusal"})
        projected = vision.prepare_messages_for_send(original, routing=vision.VisionRoutingContext(
            "fixture-model", object(), usage, use_local=mode == "blind"))
        assert original == copy.deepcopy(messages)
        assert all(block["type"] == "text" for block in projected[3]["content"])
        payload = _wire(projected, provider)
        answer = payload["messages"][2]
        if provider == "openai":
            assert answer["role"] == "tool" and answer["content"] == result
        else:
            assert answer["content"][0]["type"] == "tool_result"
            assert answer["content"][0]["content"] == result
        record_property(mode + "_payload", json.dumps(payload, ensure_ascii=False, sort_keys=True))
    from ouroboros.context_budget import MAX_MODE_LIVE_IMAGE_BLOCKS_HIGH_WATER
    assert _evict_stale_image_blocks(messages, incoming=MAX_MODE_LIVE_IMAGE_BLOCKS_HIGH_WATER)
    assert messages[2] == original[2] and messages[2]["content"] == result
    evicted = copy.deepcopy(messages)
    after = _wire(messages, provider)
    assert messages == evicted
    before_json, after_json = (json.dumps(p, ensure_ascii=False, sort_keys=True) for p in (before, after))
    record_property("before_payload", before_json)
    record_property("after_payload", after_json)
    record_property("first_changed_character", len(os.path.commonprefix([before_json, after_json])))
    if provider == "openai":
        assert [m["role"] for m in before["messages"]] == ["user", "assistant", "tool", "user"]
        assert [m["role"] for m in after["messages"]] == ["user", "assistant", "tool", "user"], after
        assert before["messages"][:3] == after["messages"][:3]
        assert after["messages"][2]["content"] == result
    else:
        for payload in (before, after):
            content = payload["messages"][2]["content"]
            assert content[0]["type"] == "tool_result", payload
            assert content[0]["tool_use_id"] == "c1" and content[0]["content"] == result
        assert before["messages"][:2] == after["messages"][:2]
