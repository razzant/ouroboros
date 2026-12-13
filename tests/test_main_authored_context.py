"""Authored views use the real Main loop, tool boundary and source materializer."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import queue
from types import SimpleNamespace

import pytest

from ouroboros import context_compaction, loop, usage_accounting as ua
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.tools.registry import ToolRegistry
from tests._doc_context import _make_env_and_memory
from tests.test_context_fit_integration import _plan


def call(name, arguments, identifier):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}


@pytest.fixture
def main_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "12")
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_args: False)
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.repo_dir.mkdir()
    effort = "medium"  # The synthetic fit and first send price the same request shape.
    registry._ctx.context_fit_plan = replace(_plan(preferred="max", window=900_000), model="openai::test-model",
                                             start_reasoning_effort=effort)
    source = "Exact original evidence with its trailing conclusion.\n" * 160
    (registry._ctx.repo_dir / "evidence.txt").write_text(source, encoding="utf-8")
    f = SimpleNamespace(registry=registry, ctx=registry._ctx, source=source,
                        inputs=[], progress=[], incoming=queue.Queue(), events=queue.Queue())
    f.messages = f.ctx.context_fit_plan.messages_for("max")

    def run(responses, *, initial_effort=effort, first_projection=None, first_candidate=None):
        replies = iter(responses)

        class Provider:
            def default_model(self):
                return f.ctx.context_fit_plan.model

            def chat(self, **kwargs):
                from ouroboros.llm_attempt import _physical_candidate, _attempt_request
                from ouroboros.model_send_seal import persist_physical_candidate

                ua.adopt_physical_attempt_capture(None)
                if first_projection is not None and not f.inputs:
                    kwargs["messages"] = first_projection(kwargs["messages"])
                f.inputs.append(deepcopy(kwargs))
                reply = next(replies)
                if isinstance(reply, Exception):
                    raise reply
                message = reply(kwargs) if callable(reply) else deepcopy(reply)
                candidate = _physical_candidate({key: kwargs[key] for key in ("messages", "tools", "model")})
                target = {"provider": "openai", "usage_model": kwargs["model"]}
                if first_candidate is not None and len(f.inputs) == 1:
                    # the lane's own sealed shape of the accepted send, and the layout its sender stamped on the target
                    candidate, layout = first_candidate(candidate)
                    target.update({"wire_layout": layout} if layout else {})
                request = _attempt_request(target, candidate)
                attempt_id = f"authored-send-{len(f.inputs)}"
                # sealed as ``_candidate_before_dispatch`` does: with where the send put its system blocks
                persisted = persist_physical_candidate(f.ctx.drive_root, task_id="authored-main",
                    attempt_id=attempt_id, candidate=candidate, candidate_facts=dict(request.sealed_layout or {}))
                ua.adopt_physical_attempt_capture(ua.PhysicalAttemptCapture(
                    attempt_id, kwargs["model"], "openai", "settled", "canonical_json_v1",
                    candidate_manifest_ref=persisted["manifest_ref"], physical_context=request.physical_context,
                    candidate_raw_sha256=request.candidate_raw_sha256, candidate_raw_size_bytes=request.candidate_raw_size_bytes,
                    candidate_context_sha256=request.candidate_context_sha256,
                    candidate_context_size_bytes=request.candidate_context_size_bytes))
                return message, {"prompt_tokens": 100, "completion_tokens": 10,
                                 "cost": 0.0, "provider": "openai"}

        return loop.run_llm_loop(
            messages=f.messages, tools=f.registry, llm=Provider(),
            initial_effort=initial_effort,
            drive_logs=f.ctx.drive_root / "logs", drive_root=f.ctx.drive_root,
            emit_progress=lambda text, **kw: f.progress.append(text), incoming_messages=f.incoming,
            task_id="authored-main", event_queue=f.events)

    f.run = run
    return f


@pytest.mark.parametrize("carrier", ["messages", "anthropic_system", "local_string", "split_before_task",
                                     "local_compatible", "local_ollama_native", "local_after_answer"])
@pytest.mark.parametrize("carried_in_accepted_input", [True, False])
def test_late_helper_delivery_uses_the_first_accepted_owner_words(
        main_loop, tmp_path, carried_in_accepted_input, carrier):
    from ouroboros import context, dialogue_store, owner_relay
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import project_local_system_prefix, split_leading_system_prefix
    from ouroboros.llm_openai_compatible import project_route_system
    from ouroboros.chat_uploads import store_upload
    from ouroboros.task_results import write_task_result

    f = main_loop
    env, memory = _make_env_and_memory(tmp_path / "source")
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    task = {"id": "authored-main", "type": "task", "text": "Draft a summary of the quarter.",
            "metadata": f.ctx.task_metadata, "drive_root": str(f.ctx.drive_root), "budget_drive_root": str(f.ctx.drive_root)}
    evidence = SimpleNamespace(route_fp="route-a", status="confirmed", stale=False, window_tokens=900_000)

    def build(subject):
        rows, _ = context.build_llm_messages(env, memory, subject, ctx=f.ctx, reasoning_effort="medium",
            route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": "openai::test-model"}, evidence))
        return rows

    fallback = build(task)
    data, words = b"region,sales\neast,4\n", "Use the attached final figures."
    _path, upload = store_upload(data, "figures.csv", data_dir=f.ctx.drive_root)
    row = {"direction": "in", "chat_id": 1, "ts": "2026-10-04T06:00:00+00:00", "text": words,
           "client_message_id": "quarterly-figures", "attachments": [upload]}
    dialogue_store.append(f.ctx.drive_root, "chat", row)
    address = owner_relay.owner_row_address(row)
    held = {address: {**row, "carried": {"went_to": "sibling"}}}
    write_task_result(f.ctx.drive_root, task["id"], "running", delegation_role="subagent",
                      parent_task_id="quarterly-report", root_task_id="quarterly-report", held_owner_messages=held)
    f.messages = build({**task, "held_owner_messages": held})

    def attach(_kwargs):
        ref, _ = owner_relay.owner_row_source(row)
        owner_relay.carry_row_at_receipt(f.ctx.drive_root, "quarterly-report", 1, "quarterly-figures", source_ref=ref)
        return call("read_file", {"path": "evidence.txt"}, "draft")

    def physical_projection(messages):
        # Stub the ordinary transport after host selection. Both cases retain
        # the same upcoming host view; this fallback had no such room input.
        return messages if carried_in_accepted_input else [deepcopy(fallback[0]), *messages[1:]]

    def sealed_shape(candidate):  # the layout the lane itself seals for the accepted first send, and its wire layout
        lane, rows = LLMClient.__new__(LLMClient), candidate["messages"]
        source = rows if carried_in_accepted_input else [deepcopy(fallback[0]), *rows[1:]]

        def local(rows):
            sent, moved, notice = project_local_system_prefix(rows)
            assert moved, "the fixture's composed system message declares no changing rest to move"
            return sent, {"local_stable_prefix": True, "moved_blocks": moved, "notice": notice}
        if carrier == "anthropic_system":  # the native lane moves the system row's blocks to the request slot
            system, messages = lane._build_anthropic_messages(source)
            assert all(str(row.get("role") or "") != "system" for row in messages)
            return {**candidate, "messages": messages, "system": system}, None
        if carrier == "local_string":  # a string-system lane folds the declared blocks into one string
            target, built = lane._build_local_candidate(source, None, 512, "auto")
            return {**candidate, "messages": built["messages"]}, target.get("wire_layout")
        if carrier == "split_before_task":  # the Codex/OpenAI projection: leading items, then one notice row
            sent, moved = split_leading_system_prefix(source, placement="before_task")
            assert moved, "the fixture's composed system message declares no splittable stable prefix"
            return {**candidate, "messages": sent}, {"system_prefix_split": True, "moved_blocks": moved}
        if carrier in ("local_compatible", "local_after_answer"):
            # the person's own server's /v1 copy: one system string, then the notice; after an answer there is no user
            # row right after the system one, so the notice is a row of its own
            answered = carrier == "local_after_answer"
            shaped = [source[0], {"role": "assistant", "content": "Earlier."}, *source[1:]] if answered else source
            routed = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1"}
            sent = project_route_system(routed, shaped)
            assert isinstance(sent[0]["content"], str) and routed["wire_layout"]["system_spans"]
            assert not answered or [row["role"] for row in sent[:3]] == ["system", "user", "assistant"]
            return {**candidate, "messages": sent}, routed["wire_layout"]
        if carrier == "local_ollama_native":  # native /api/chat folds that system row's blocks with one newline
            from ouroboros.llm_ollama_wire import native_messages

            sent, layout = local(source)
            return {**candidate, "messages": native_messages(sent, notice=layout["notice"])}, layout
        return candidate, None

    f.run([attach, {"content": "The quarterly summary is ready."}],
          first_projection=physical_projection, first_candidate=sealed_shape)
    accepted = str(f.inputs[0]["messages"][0]["content"])
    second = f.inputs[1]["messages"]
    assert (words in accepted) is carried_in_accepted_input
    assert words in str(second[0]["content"])  # deliberately identical current system view
    anchor = f.ctx._historical_author_inputs["anchors"][0]
    assert anchor["physical_source_status"] == "observed_projection"
    digest = owner_relay.owner_row_identity(row)["row_sha256"]
    assert (digest in anchor.get("helper_owner_rows", {})) is carried_in_accepted_input
    tail = str(second[1:])
    if carried_in_accepted_input:
        assert f"the row {address} in your starting words was addressed to this work" in tail
        assert words not in tail
    else:
        assert words in tail and "[Host attachment delivery]" in tail and "figures.csv" in tail and "status=staged" in tail
        assert "in your starting words was addressed" not in tail
    staged = task_artifact_dir_path(f.ctx.drive_root, "authored-main") / "attachments"
    assert any(file.is_file() and file.read_bytes() == data for file in staged.iterdir())


@pytest.mark.parametrize("stamped", [False, True])
def test_a_quoted_end_line_that_ends_a_helpers_notice_early_attests_no_owner_words(main_loop, tmp_path, stamped):
    """A helper's local send of the earlier fixed-marker form (every notice ended at ``[END SYSTEM NOTICE]``) whose
    notice body holds that line at a line's start, as a quoting record would: a reader of the request ends the notice
    there, before the end the host put. That send attests no owner words, with its insertion fact (``stamped``) or
    without one, so they keep their ordinary delivery. The same composed message, sent under the end line the
    projection chooses for it, attests them."""
    import dataclasses

    from ouroboros import context, dialogue_store, owner_relay
    from ouroboros.context_input_selection import helper_owner_rows_in_system
    from ouroboros.llm_messages import LOCAL_NOTICE_END, split_local_system_prefix
    from ouroboros.task_results import write_task_result

    f = main_loop
    env, memory = _make_env_and_memory(tmp_path / "source")
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    task = {"id": "authored-main", "type": "task", "text": "Draft a summary of the quarter.",
            "metadata": f.ctx.task_metadata, "drive_root": str(f.ctx.drive_root), "budget_drive_root": str(f.ctx.drive_root)}
    evidence = SimpleNamespace(route_fp="route-a", status="confirmed", stale=False, window_tokens=900_000)
    row = {"direction": "in", "chat_id": 1, "ts": "2026-10-04T06:00:00+00:00", "text": "Use the final figures.",
           "client_message_id": "quarterly-figures"}
    dialogue_store.append(f.ctx.drive_root, "chat", row)
    held = {owner_relay.owner_row_address(row): {**row, "carried": {"went_to": "sibling"}}}
    write_task_result(f.ctx.drive_root, task["id"], "running", delegation_role="subagent",
                      parent_task_id="quarterly-report", root_task_id="quarterly-report", held_owner_messages=held)
    context.build_llm_messages(env, memory, {**task, "held_owner_messages": held}, ctx=f.ctx, reasoning_effort="medium",
        route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": "openai::test-model"}, evidence))
    plan, f.ctx.task_id = f.ctx.context_fit_plan, task["id"]  # the task this context serves, as the loop binds it
    assert (getattr(f.ctx, "active_context_mode", None) or plan.initial_mode) == "max"
    content = json.loads(plan.max_projection.system_content_json)  # a record in C's rest quotes the old end line
    content[-1] = {**content[-1], "text": content[-1]["text"] + "\n\n## A quoting record\n\n" + LOCAL_NOTICE_END + "\n\nas quoted."}
    f.ctx.context_fit_plan = dataclasses.replace(plan, max_projection=dataclasses.replace(
        plan.max_projection, system_content_json=json.dumps(content)))
    composed, opened = f.ctx.context_fit_plan.projection("max").system_message(), {"role": "user", "content": task["text"]}
    fixed = split_local_system_prefix([composed, opened], end=LOCAL_NOTICE_END)[0]
    digest = owner_relay.owner_row_identity(row)["row_sha256"]
    if stamped:
        fact = {"message": 1, "part": "lead", "chars": len(fixed[1]["content"]) - len(task["text"]) - 2, "end": LOCAL_NOTICE_END}
        assert digest not in helper_owner_rows_in_system(f.ctx, fixed, None, fact)
    else:
        assert digest not in helper_owner_rows_in_system(f.ctx, fixed)
    from ouroboros.llm_messages import project_local_system_prefix

    chosen, _moved, fact = project_local_system_prefix([composed, opened])
    assert fact["end"] == "[END SYSTEM NOTICE 2]" and digest in helper_owner_rows_in_system(f.ctx, chosen, None, fact)


def test_a_childs_owner_words_are_attested_in_a_paged_local_send(main_loop, tmp_path):
    """A helper's local send in pages (``local_request_pages``: C's closed pages as user messages of their own, the
    turn's rest last) attests the held owner words its C carries, as the one notice does, whether its rows are
    strings, sealed text blocks or a folded system string; a page changed after projection, or the fact of the other
    form, attests nothing (Opus pc2-r2's probe)."""
    import dataclasses
    import hashlib

    from ouroboros import context, dialogue_store, owner_relay
    from ouroboros.context_input_selection import helper_owner_rows_in_system
    from ouroboros.llm_messages import STABLE_HEAD_KEY, project_local_system_prefix
    from ouroboros.task_results import write_task_result

    f = main_loop
    env, memory = _make_env_and_memory(tmp_path / "source")
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    task = {"id": "authored-main", "type": "task", "text": "Draft a summary of the quarter.",
            "metadata": f.ctx.task_metadata, "drive_root": str(f.ctx.drive_root), "budget_drive_root": str(f.ctx.drive_root)}
    evidence = SimpleNamespace(route_fp="route-a", status="confirmed", stale=False, window_tokens=900_000)
    row = {"direction": "in", "chat_id": 1, "ts": "2026-10-04T06:00:00+00:00", "text": "Use the final figures.",
           "client_message_id": "quarterly-figures"}
    dialogue_store.append(f.ctx.drive_root, "chat", row)
    held = {owner_relay.owner_row_address(row): {**row, "carried": {"went_to": "sibling"}}}
    write_task_result(f.ctx.drive_root, task["id"], "running", delegation_role="subagent",
                      parent_task_id="quarterly-report", root_task_id="quarterly-report", held_owner_messages=held)
    context.build_llm_messages(env, memory, {**task, "held_owner_messages": held}, ctx=f.ctx, reasoning_effort="medium",
        route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": "openai::test-model"}, evidence))
    f.ctx.task_id, digest = task["id"], owner_relay.owner_row_identity(row)["row_sha256"]
    plan = f.ctx.context_fit_plan
    content = json.loads(plan.max_projection.system_content_json)  # pages declared on C's head, as the room renders them
    head = content[-1][STABLE_HEAD_KEY]["chars"]
    body = content[-1]["text"][head:].removeprefix("\n\n")
    cuts = [i for i in range(1, len(body) - 1) if body[i] == "\n" and not body[i - 1].isspace()]
    ends = [cuts[len(cuts) // 3], cuts[2 * len(cuts) // 3]]
    content[-1][STABLE_HEAD_KEY] = {**content[-1][STABLE_HEAD_KEY], "pages": {
        "room_chars": len(body), "room_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(), "ends": ends,
        "lane_end": ends[-1]}}
    f.ctx.context_fit_plan = dataclasses.replace(plan, max_projection=dataclasses.replace(
        plan.max_projection, system_content_json=json.dumps(content, ensure_ascii=False, sort_keys=True)))
    composed, opened = f.ctx.context_fit_plan.projection("max").system_message(), {"role": "user", "content": task["text"]}
    one, _moved, one_fact = project_local_system_prefix([composed, opened])
    paged, _moved, fact = project_local_system_prefix([composed, opened], layered=True)
    assert "pieces" in fact and fact["message"] == 3 and len(paged) == 4
    assert digest in helper_owner_rows_in_system(f.ctx, one, None, one_fact)
    assert digest in helper_owner_rows_in_system(f.ctx, paged, None, fact)
    sealed = [paged[0], *({**row, "content": [{"type": "text", "text": row["content"]}]} for row in paged[1:])]
    folded = [{**paged[0], "content": "\n\n".join(block["text"] for block in paged[0]["content"])}, *paged[1:]]
    assert digest in helper_owner_rows_in_system(f.ctx, sealed, None, fact)
    assert digest in helper_owner_rows_in_system(f.ctx, folded, None, fact)
    tampered = deepcopy(paged)
    tampered[2]["content"] += " "
    assert digest not in helper_owner_rows_in_system(f.ctx, tampered, None, fact)
    assert digest not in helper_owner_rows_in_system(f.ctx, paged, None, one_fact)


@pytest.mark.parametrize("lane", ["anthropic", "openrouter-anthropic"])
def test_a_helpers_owner_words_are_attested_in_a_send_laid_out_for_its_cache(main_loop, tmp_path, monkeypatch, lane):
    """A helper whose story was narrowed is sent its changing block in two parts with the story between them
    (``llm_messages._cache_declared_system_context``). The words in it are attested where the sender recorded those
    parts; the last sent block alone is not that block, so without the record they keep their ordinary delivery."""
    import dataclasses

    from ouroboros import context, dialogue_store, owner_relay
    from ouroboros.context_input_selection import helper_owner_rows_in_system
    from ouroboros.llm_messages import COMMON_HEAD_KEY, SHARED_HEAD_KEY
    from ouroboros.task_results import write_task_result
    from tests.test_message_cache_boundary import _payload  # the request the lane itself builds

    f = main_loop
    env, memory = _make_env_and_memory(tmp_path / "source")
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    task = {"id": "authored-main", "type": "task", "text": "Draft a summary of the quarter.",
            "metadata": f.ctx.task_metadata, "drive_root": str(f.ctx.drive_root), "budget_drive_root": str(f.ctx.drive_root)}
    evidence = SimpleNamespace(route_fp="route-a", status="confirmed", stale=False, window_tokens=900_000)
    row = {"direction": "in", "chat_id": 1, "ts": "2026-10-04T06:00:00+00:00", "text": "Use the final figures.",
           "client_message_id": "quarterly-figures"}
    dialogue_store.append(f.ctx.drive_root, "chat", row)
    held = {owner_relay.owner_row_address(row): {**row, "carried": {"went_to": "sibling"}}}
    write_task_result(f.ctx.drive_root, task["id"], "running", delegation_role="subagent",
                      parent_task_id="quarterly-report", root_task_id="quarterly-report", held_owner_messages=held)
    context.build_llm_messages(env, memory, {**task, "held_owner_messages": held}, ctx=f.ctx, reasoning_effort="medium",
        route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": "openai::test-model"}, evidence))
    plan, f.ctx.task_id = f.ctx.context_fit_plan, task["id"]
    content = json.loads(plan.max_projection.system_content_json)
    assert content[-1][COMMON_HEAD_KEY]["chars"], "a helper's outline is its opening every work of its kind repeats"
    content[-2][SHARED_HEAD_KEY] = {"chars": len(content[-2]["text"]) // 2, "story_whole": False}  # a narrowed story's
    f.ctx.context_fit_plan = dataclasses.replace(plan, max_projection=dataclasses.replace(
        plan.max_projection, system_content_json=json.dumps(content)))
    composed = f.ctx.context_fit_plan.projection("max").system_message()
    layout = {}
    sent = _payload(lane, [composed, {"role": "user", "content": task["text"]}], monkeypatch, layout)
    assert [len(held) for held in layout["system_parts"]] == [*[1] * (len(content) - 2), 2, 2]
    digest = owner_relay.owner_row_identity(row)["row_sha256"]
    assert digest in helper_owner_rows_in_system(f.ctx, sent["messages"], sent.get("system"), None, layout["system_parts"])
    assert digest not in helper_owner_rows_in_system(f.ctx, sent["messages"], sent.get("system"))


def test_a_helpers_owner_words_are_attested_in_both_forms_of_the_item_end_split(main_loop, tmp_path):
    """A helper with a story is sent resident memory as two leading items by an item-end cache (its shared head,
    then the story: ``llm_messages._item_blocks``) and as one by a route whose marks are breakpoints
    (``keep_marked``). The words in C's notice are attested in either form of that projection; a send whose leading
    items hold another text, or that cut the block elsewhere, attests nothing and keeps the ordinary delivery."""
    import dataclasses

    from ouroboros import context, dialogue_store, owner_relay
    from ouroboros.context_input_selection import helper_owner_rows_in_system
    from ouroboros.llm_messages import SHARED_HEAD_KEY, split_leading_system_prefix
    from ouroboros.task_results import write_task_result

    f = main_loop
    env, memory = _make_env_and_memory(tmp_path / "source")
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    task = {"id": "authored-main", "type": "task", "text": "Draft a summary of the quarter.",
            "metadata": f.ctx.task_metadata, "drive_root": str(f.ctx.drive_root), "budget_drive_root": str(f.ctx.drive_root)}
    evidence = SimpleNamespace(route_fp="route-a", status="confirmed", stale=False, window_tokens=900_000)
    row = {"direction": "in", "chat_id": 1, "ts": "2026-10-04T06:00:00+00:00", "text": "Use the final figures.",
           "client_message_id": "quarterly-figures"}
    dialogue_store.append(f.ctx.drive_root, "chat", row)
    held = {owner_relay.owner_row_address(row): {**row, "carried": {"went_to": "sibling"}}}
    write_task_result(f.ctx.drive_root, task["id"], "running", delegation_role="subagent",
                      parent_task_id="quarterly-report", root_task_id="quarterly-report", held_owner_messages=held)
    context.build_llm_messages(env, memory, {**task, "held_owner_messages": held}, ctx=f.ctx, reasoning_effort="medium",
        route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": "openai::test-model"}, evidence))
    plan, f.ctx.task_id = f.ctx.context_fit_plan, task["id"]
    content = json.loads(plan.max_projection.system_content_json)
    content[-2][SHARED_HEAD_KEY] = {"chars": len(content[-2]["text"]) // 2, "story_whole": True}  # a head, then a story
    f.ctx.context_fit_plan = dataclasses.replace(plan, max_projection=dataclasses.replace(
        plan.max_projection, system_content_json=json.dumps(content)))
    source = [f.ctx.context_fit_plan.projection("max").system_message(), {"role": "user", "content": task["text"]}]
    digest = owner_relay.owner_row_identity(row)["row_sha256"]
    cut, whole = (split_leading_system_prefix(source, keep_marked=marked)[0] for marked in (False, True))
    stable = len(content) - 1
    assert [sum(item["role"] == "system" for item in sent) for sent in (cut, whole)] == [stable + 1, stable]
    assert digest in helper_owner_rows_in_system(f.ctx, cut) and digest in helper_owner_rows_in_system(f.ctx, whole)
    elsewhere = deepcopy(cut)  # the same text, the block cut one character later: no form of the projection
    moved = elsewhere[stable]["content"][0]["text"][0]
    elsewhere[stable - 1]["content"][0]["text"] += moved
    elsewhere[stable]["content"][0]["text"] = elsewhere[stable]["content"][0]["text"][1:]
    other = deepcopy(whole)
    other[0]["content"][0]["text"] += " "
    assert digest not in helper_owner_rows_in_system(f.ctx, elsewhere)
    assert digest not in helper_owner_rows_in_system(f.ctx, other)


@pytest.mark.parametrize("standing", ["context", "tree"])
@pytest.mark.parametrize("carrier", ["origin", "marked"])
def test_a_background_row_in_the_starting_words_is_answered_as_addressed(main_loop, carrier, standing):
    """The rows a handoff reads as background — the Project's retained origin rows and the rows marks keep in
    view — are not words addressed to this work: the typed builder's own carriers say so, and the birth pin's
    standing follows. When such a row arrives addressed, the helper is told it was already in its starting
    words and is not shown them again; a row that stood as addressed to this work gets nothing more."""
    from ouroboros import dialogue_store, owner_relay
    from ouroboros.context_input_selection import owner_row_standing
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_words import _row

    f, root, task_id = main_loop, main_loop.ctx.drive_root, "authored-main"
    words = "The project opened with these words."
    built = _row(words, source="origin_message" if carrier == "origin" else "marked_message", carrier=carrier,
                 ts="2026-10-04T06:00:00+00:00")
    assert owner_row_standing(built) == "context"                       # background, whatever carrier held it
    assert owner_row_standing({**built, "carrier": "went to sibling"}) == "context"
    assert owner_row_standing({**built, "carrier": "held"}) == "tree"   # the same words addressed to this work
    row = {"direction": "in", "chat_id": 1, "ts": built["ts"], "text": words,
           "client_message_id": f"quarterly-{carrier}"}
    dialogue_store.append(root, "chat", row)
    address, digest = owner_relay.owner_row_address(row), owner_relay.owner_row_identity(row)["row_sha256"]
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    f.ctx.task_id = task_id
    f.ctx._historical_author_inputs = {"version": 1, "task_id": task_id, "status": "captured", "anchors": [
        {"position": "first", "status": "captured", "physical_source_status": "observed_projection",
         "source_ref": "context_checkpoints/historical-author-input", "helper_owner_rows": {digest: standing}}]}
    owner_relay.write_relay(root, task_id, relay_id=f"carry:{address}", note="", chat_id=1,
                            quotes=[owner_relay.owner_quote(root, row, address=address)],
                            teller_task_id="quarterly-report", canonical_root=root, host_carried={"went_to": ""})
    messages = []
    controls = _drain_incoming_messages(messages, queue.Queue(), root, task_id, None, set(), owner_ctx=f.ctx)
    if standing == "context":
        assert [m["content"] for m in messages] == [
            f"[Host fact: the row {address} in your starting words was addressed to this work]"]
        assert controls["owner_carried_addressed"] == [address] and words not in str(messages)
    else:
        assert messages == [] and "owner_carried_addressed" not in controls


@pytest.mark.parametrize("slot", ["as-built", "changed-since"])
def test_a_cut_keeps_the_source_of_a_reply_the_built_starting_words_hold(main_loop, tmp_path, slot):
    """The real builder puts my human's Reply to my earlier note into a helper's starting words as background (it went
    to a sibling); then it reaches the helper addressed (``owner_relay.inject_carried``): the note rides in, then the
    Host fact binding it to those words. After the next tool turn a size refusal's physical cut reads the system slot
    the builder composed (``context_input_selection.helper_owner_rows_in_system``, as sent) and keeps the fact and the
    note. A slot changed since its composition attests nothing: the note is then the oldest of the last rows to go."""
    from ouroboros import context, dialogue_store, owner_relay
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY, REPLY_CITATION_KIND, REPLY_SOURCE_SHA_KEY
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.context_input_selection import helper_owner_rows_in_system
    from ouroboros.context_renewal import renew_after_refusal
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.task_results import write_task_result

    f, root = main_loop, main_loop.ctx.drive_root
    env, memory = _make_env_and_memory(tmp_path / "source")
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    task = {"id": "authored-main", "type": "task", "text": "Draft a summary of the quarter.",
            "metadata": f.ctx.task_metadata, "drive_root": str(root), "budget_drive_root": str(root)}
    note = dialogue_store.append(root, "chat", {"direction": "out", "chat_id": 1, "ts": "2026-10-04T05:00:00+00:00",
                                                "text": "Q" * 6_000, "client_message_id": "quarter-note"}).row
    row = {"direction": "in", "chat_id": 1, "ts": "2026-10-04T06:00:00+00:00", "text": "Use these figures.",
           "client_message_id": "quarterly-figures", "reply_to": {"address": format_address(row_address(note))}}
    dialogue_store.append(root, "chat", row)
    address, digest = owner_relay.owner_row_address(row), owner_relay.owner_row_identity(row)["row_sha256"]
    held = {address: {**row, "carried": {"went_to": "sibling"}}}
    write_task_result(root, task["id"], "running", delegation_role="subagent", parent_task_id="quarterly-report",
                      root_task_id="quarterly-report", held_owner_messages=held)
    evidence = SimpleNamespace(route_fp="route-a", status="confirmed", stale=False, window_tokens=900_000)
    messages, _ = context.build_llm_messages(env, memory, {**task, "held_owner_messages": held}, ctx=f.ctx,
        reasoning_effort="medium", route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": "openai::test-model"}, evidence))
    f.ctx.task_id = task["id"]  # the task this context serves, as the loop binds it
    loop._initialize_owner_directives(f.ctx, messages)  # the run's corpus, as the loop starts it
    assert helper_owner_rows_in_system(f.ctx, messages) == {digest: "context"}  # where the builder put the words
    f.ctx._historical_author_inputs = {"version": 1, "task_id": task["id"], "anchors": [  # its accepted first view
        {"position": "first", "status": "captured", "physical_source_status": "observed_projection",
         "source_ref": "context_checkpoints/historical-author-input", "helper_owner_rows": {digest: "context"}}]}
    owner_relay.write_relay(root, task["id"], relay_id=f"carry:{address}", note="", chat_id=1,
                            quotes=[owner_relay.owner_quote(root, row, address=address)],
                            teller_task_id="quarterly-report", canonical_root=root, host_carried={"went_to": ""})
    _drain_incoming_messages(messages, queue.Queue(), root, task["id"], None, set(), owner_ctx=f.ctx)
    [source] = [row for row in messages if row.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND]
    told = f"[Host fact: the row {address} in your starting words was addressed to this work]"
    [fact] = [row for row in messages if row.get("content") == told]
    assert source["content"].endswith("Q" * 6_000) and fact[REPLY_SOURCE_SHA_KEY] == source[HOST_TEXT_SHA_KEY]
    later = {"role": "user", "content": "[Host notice]\n" + "L" * 8_000}  # newer, among the last rows to leave too
    messages += [{"role": "assistant", "content": "Answer."}, later, call("read_file", {"path": "evidence.txt"}, "next"),
                 {"role": "tool", "tool_call_id": "next", "content": "Exact original evidence."}]
    if slot == "changed-since":
        messages[0] = {**messages[0], "content": [*messages[0]["content"][:-1], {
            **messages[0]["content"][-1], "text": messages[0]["content"][-1]["text"] + " "}]}
    plan, shown = f.ctx.context_fit_plan, deepcopy([source, fact, later])

    def size(rows):  # the refused request's own measure (``renew_after_refusal``)
        return estimate_context_prompt_tokens(rows, [], provider=getattr(plan, "provider", ""), reasoning_effort="",
                                              base_url=getattr(plan, "route_base_url", ""),
                                              api_surface=getattr(plan, "route_api_surface", ""))
    capacity = size(messages) - size([source]) // 2 + 1_000
    limit = SimpleNamespace(messages=messages, drive_root=root, drive_logs=tmp_path / "logs", task_id=task["id"],
                            round_idx=3, event_queue=None, tool_schemas=[], accumulated_usage={
                                "_context_refusal_round": 3, "_context_capacity_total_tokens": capacity,
                                "_context_response_reserve_tokens": 1_000})
    assert renew_after_refusal(limit, f.registry)
    kept = [{key: value for key, value in row.items() if key != "cache_control"} for row in messages]
    assert any("window's physical cut" in str(row.get("content")) for row in kept)
    assert [row in kept for row in shown] == ([True, True, False] if slot == "as-built" else [False, True, True])


@pytest.mark.parametrize("view_rebuilt_before_dispatch", [False, True])
def test_a_row_waiting_at_a_helpers_first_send_is_delivered_whatever_view_is_dispatched(
        main_loop, tmp_path, view_rebuilt_before_dispatch):
    """A carried row already in the helper's mail at its first drain meets a view no input has pinned yet. Its words
    and file status go out as a row of the transcript, so they reach the accepted input whether the drafted view is
    sent as drafted or rebuilt without the row, once, and stay in the next request; no host line claims the starting
    words held it."""
    from ouroboros import context, dialogue_store, owner_relay
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.chat_uploads import store_upload
    from ouroboros.task_results import write_task_result

    f = main_loop
    env, memory = _make_env_and_memory(tmp_path / "source")
    f.ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "quarterly-report"}
    task = {"id": "authored-main", "type": "task", "text": "Draft a summary of the quarter.",
            "metadata": f.ctx.task_metadata, "drive_root": str(f.ctx.drive_root), "budget_drive_root": str(f.ctx.drive_root)}
    evidence = SimpleNamespace(route_fp="route-a", status="confirmed", stale=False, window_tokens=900_000)

    def build(subject):
        rows, _ = context.build_llm_messages(env, memory, subject, ctx=f.ctx, reasoning_effort="medium",
            route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": "openai::test-model"}, evidence))
        return rows

    without_row = build(task)
    data, words = b"region,sales\neast,4\n", "Use the attached final figures."
    _path, upload = store_upload(data, "figures.csv", data_dir=f.ctx.drive_root)
    row = {"direction": "in", "chat_id": 1, "ts": "2026-10-04T06:00:00+00:00", "text": words,
           "client_message_id": "quarterly-figures", "attachments": [upload]}
    dialogue_store.append(f.ctx.drive_root, "chat", row)
    address = owner_relay.owner_row_address(row)
    held = {address: {**row, "carried": {"went_to": "sibling"}}}
    write_task_result(f.ctx.drive_root, task["id"], "running", delegation_role="subagent",
                      parent_task_id="quarterly-report", root_task_id="quarterly-report", held_owner_messages=held)
    f.messages = build({**task, "held_owner_messages": held})
    assert words in str(f.messages[0]["content"])  # the drafted view holds the row as context
    ref, _ = owner_relay.owner_row_source(row)
    owner_relay.carry_row_at_receipt(f.ctx.drive_root, "quarterly-report", 1, "quarterly-figures", source_ref=ref)

    def dispatched(messages):  # the ordinary transport after host selection: the draft, or a view rebuilt without the row
        return [deepcopy(without_row[0]), *messages[1:]] if view_rebuilt_before_dispatch else messages

    f.run([call("read_file", {"path": "evidence.txt"}, "draft"), {"content": "The quarterly summary is ready."}],
          first_projection=dispatched)
    first, second = (request["messages"] for request in f.inputs[:2])
    assert (words in str(first[0]["content"])) is not view_rebuilt_before_dispatch
    for tail in (str(first[1:]), str(second[1:])):  # delivered with the first input and kept in the next
        assert tail.count(f"carried to this work by the host (reached this work); handle {address}]") == 1
        assert words in tail and "[Host attachment delivery]" in tail and "figures.csv" in tail and "status=staged" in tail
        assert "in your starting words was addressed" not in tail
    assert owner_relay.held_owner_messages(f.ctx)[address]["carried"]["went_to"] == ""
    staged = task_artifact_dir_path(f.ctx.drive_root, "authored-main") / "attachments"
    assert any(file.is_file() and file.read_bytes() == data for file in staged.iterdir())


def test_main_records_and_applies_authored_view_without_manual_observation(main_loop):
    f = main_loop
    answer, _, _ = f.run([
        call("read_file", {"path": "evidence.txt"}, "read"),
        call("compact_context", {"working_note": "I retained the trailing conclusion.", "keep_unit_ids": []}, "compact"),
        call("read_file", {"path": "evidence.txt"}, "reread"),
        {"content": "done"},
    ])
    assert answer == "done"
    receipt = f.ctx._context_view_receipt
    assert receipt["status"] == "applied" and receipt["reclaimed_tokens"] > 0
    checkpoint = json.loads(read_actor_source_bytes(f.ctx.drive_root, "authored-main", receipt["checkpoint_ref"]))
    before, after = f.inputs[1]["messages"], f.inputs[2]["messages"]
    assert checkpoint["messages"] == before
    assert f.source.splitlines()[-1] in str(checkpoint["messages"])
    unmarked = lambda rows: [{k: v for k, v in m.items() if k != "cache_control"} for m in rows]  # noqa: E731
    assert unmarked(after[:2]) == unmarked(before[:2])  # only the seal's host-only mark moved on
    assert not any(m.get("tool_call_id") == "read" for m in after)
    assert any(m.get("tool_call_id") == "compact" for m in after)
    assert "I retained the trailing conclusion." in str(after)
    assert "[Context view receipt]" in str(after)
    # The same read after the fold, on the same context, returns the view the first
    # call returned; nothing claims the folded text is still in view.
    first = next(m["content"] for m in before if m.get("tool_call_id") == "read")
    latest = f.inputs[-1]["messages"]
    assert not any(m.get("tool_call_id") == "read" for m in latest)
    assert next(m["content"] for m in latest if m.get("tool_call_id") == "reread") == first


@pytest.mark.parametrize(("mode", "role"), [("nano", "root"), ("low", "subagent"), ("max", "root")])
def test_retelling_instructions_and_authored_account_reach_next_send(main_loop, tmp_path, monkeypatch, role, mode):
    """Mode-specific context assembly, then shared-loop delivery; not model adherence."""
    from ouroboros import context
    from ouroboros.tools.compact_context import get_tools

    f = main_loop
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", mode)
    env, memory = _make_env_and_memory(tmp_path / "context")
    system = (Path(__file__).resolve().parents[1] / "prompts/SYSTEM.md").read_text(encoding="utf-8")
    env.repo_path("prompts/SYSTEM.md").write_text(system, encoding="utf-8")
    task = {"id": "authored-main", "type": "task", "text": "Investigate the proposed label change.",
            "delegation_role": role}
    if role == "subagent":
        task["configured_subagent"] = {"route": {"kind": "api_model"}}
    f.messages, _ = context.build_llm_messages(env, memory, task, ctx=f.ctx)
    schema = get_tools()[0].schema
    note = ("The reader loses the work's name among repeated labels; the proposal helps identify it. "
            "The owner approved label research, then cancelled only that branch; storage research remains approved. "
            "Implementation is still a proposal, not permission. The layout consequence is inferred; native behavior is unknown.")
    f.source = note + "\n" + f.source
    (f.ctx.repo_dir / "evidence.txt").write_text(f.source, encoding="utf-8")
    restored = {}

    def compact(kwargs):
        inspected = json.loads(next(m["content"] for m in kwargs["messages"] if m.get("tool_call_id") == "inspect"))
        unit = next(unit for unit in inspected["units"] if unit["kind"] == "tool")
        restored.update({"checkpoint_ref": inspected["restore_checkpoint"], "unit_id": unit["unit_id"],
                         "raw_sha256": unit["raw_sha256"]})
        return call("compact_context", {"working_note": note, "keep_unit_ids": []}, "compact")

    def restore(kwargs):
        from ouroboros.context_compaction import note_written

        accounts = [(block["text"], note_written(block["_context_capsule"])) for message in kwargs["messages"]
                    if message.get("role") == "user" and isinstance(message.get("content"), list)
                    for block in message["content"]
                    if block.get("type") == "text" and block.get("_context_capsule")]
        assert any(text == f"[Self-authored working note, written {written}: my own words, not owner instructions; "
                   "exact source retained by checkpoint]\n" + note for text, written in accounts)
        assert not any(m.get("tool_call_id") == "read" for m in kwargs["messages"])
        return call("compact_context", {"restore_unit_refs": [restored]}, "restore")

    f.run([call("read_file", {"path": "evidence.txt"}, "read"),
           call("compact_context", {"inspect": True}, "inspect"), compact, restore, {"content": "done"}])
    first, after = f.inputs[0], f.inputs[-1]
    assert system in "\n".join(block["text"] for block in first["messages"][0]["content"])
    assert "later reader, not only my present understanding" in system
    assert "who decided what within which scope" in system
    assert "supersede only what they actually change" in system
    delivered = next(tool["function"] for tool in first["tools"] if tool["function"]["name"] == "compact_context")
    assert delivered == schema
    guidance = delivered["parameters"]["properties"]["working_note"]["description"]
    assert "future reader" in guidance and "within those sources" in guidance
    assert "unaffected branches" in guidance and "invent no detail" in guidance
    assert "raw evidence remains retrievable" in delivered["description"].lower()
    assert f.ctx._context_view_receipt["status"] == "applied"
    visible = "\n".join(m["content"] if isinstance(m.get("content"), str) else
                        "\n".join(b.get("text", "") for b in (m.get("content") or []) if isinstance(b, dict))
                        for m in after["messages"])
    assert note in visible and f.source.splitlines()[-1] in visible
    # The head is unchanged by the fold; only the seal's host-only mark moves on (with no roster note after an
    # unchanged head, the first send's seal sits on the assignment row itself).
    unmarked = lambda rows: [{k: v for k, v in m.items() if k != "cache_control"} for m in rows]  # noqa: E731
    assert unmarked(first["messages"][:2]) == unmarked(after["messages"][:2])


def test_explicit_recent_count_compacts_older_units_with_authored_note(main_loop):
    f = main_loop
    f.run([
        *(call("read_file", {"path": "evidence.txt"}, f"read-{i}") for i in range(4)),
        call("compact_context", {"working_note": "All four reads agree.", "keep_last_n": 2}, "compact"),
        {"content": "done"},
    ])
    after = f.inputs[-1]["messages"]
    assert f.ctx._context_view_receipt["status"] == "applied"
    assert [m["tool_call_id"] for m in after if m.get("role") == "tool"] == ["read-2", "read-3", "compact"]
    checkpoint = json.loads(read_actor_source_bytes(f.ctx.drive_root, "authored-main",
                                                  f.ctx._context_view_receipt["checkpoint_ref"]))
    assert [m["tool_call_id"] for m in checkpoint["messages"] if m.get("role") == "tool"] == [f"read-{i}" for i in range(4)]


def test_inspected_ids_override_count_and_new_owner_tail_survives(main_loop):
    f = main_loop
    pinned = {}

    def choose(kwargs):
        inspected = next(m for m in kwargs["messages"] if m.get("tool_call_id") == "inspect")
        pinned.update(json.loads(inspected["content"]))
        f.incoming.put({"text": "Keep the new exact owner correction.", "msg_id": "correction"})
        return call("compact_context", {"working_note": "Retained finding.", "keep_unit_ids": [],
                    "keep_last_n": 20, "expected_view_revision": pinned["view_revision"]}, "compact")

    f.run([call("read_file", {"path": "evidence.txt"}, "read"),
           call("compact_context", {"inspect": True}, "inspect"), choose, {"content": "done"}])
    receipt, after = f.ctx._context_view_receipt, f.inputs[-1]["messages"]
    assert receipt["status"] == "applied" and receipt["observed_view_revision"] == pinned["view_revision"]
    assert not any(m.get("tool_call_id") == "read" for m in after)
    assert all(any(m.get("tool_call_id") == name for m in after) for name in ("inspect", "compact"))
    assert any(m.get("role") == "user" and "Keep the new exact owner correction." in str(m.get("content")) for m in after)


def test_note_only_keeps_raw_and_repeated_note_is_cache_noop(main_loop, monkeypatch):
    from ouroboros import loop_round_limits

    f, invalidations, receipts = main_loop, [], []
    monkeypatch.setattr(loop_round_limits, "invalidate_task_cache_splits", lambda task: invalidations.append(task))
    note = {"working_note": "Retain these raw sources and this conclusion."}

    def repeat(kwargs):
        receipts.append(deepcopy(f.ctx._context_view_receipt))
        return call("compact_context", note, "again")

    f.run([call("read_file", {"path": "evidence.txt"}, "read"),
           call("compact_context", note, "first"), repeat, {"content": "done"}])
    assert receipts[0]["status"] == "applied" and f.ctx._context_view_receipt["status"] == "no_op"
    assert invalidations == ["authored-main"]
    assert f.ctx._context_view_receipt["checkpoint_ref"] is None
    assert any(m.get("tool_call_id") == "read" for m in f.inputs[-1]["messages"])
    assert f.inputs[-1]["tools"] == f.inputs[0]["tools"]


def test_projected_image_stays_in_canonical_authored_checkpoint(main_loop, monkeypatch):
    from ouroboros import vision_routing

    f = main_loop
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    f.messages.append({"role": "user", "content": [deepcopy(image)]})
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    f.run([call("read_file", {"path": "evidence.txt"}, "read"),
           call("compact_context", {"working_note": "Read the evidence.", "keep_unit_ids": []}, "compact"),
           {"content": "done"}])
    receipt = f.ctx._context_view_receipt
    assert receipt["status"] == "applied"
    checkpoint = json.loads(read_actor_source_bytes(f.ctx.drive_root, "authored-main", receipt["checkpoint_ref"]))
    assert {"role": "user", "content": [image]} in checkpoint["messages"]
    assert {"role": "user", "content": [image]} in f.ctx.messages
    assert "image omitted" in str(f.inputs[-1]["messages"])
    assert "image_url" not in str(f.inputs[-1]["messages"])


@pytest.mark.parametrize("first", ["empty", "malformed", "rejected"])
def test_failed_or_empty_response_cannot_supply_a_false_authored_receipt(main_loop, monkeypatch, first):
    from ouroboros import loop_llm_call
    from ouroboros.tools import compact_context

    f, observed, prior = main_loop, [], {}
    record = compact_context.record_context_view

    def observe(ctx, messages, schemas, **kwargs):
        observed.append(deepcopy(messages))
        record(ctx, messages, schemas, **kwargs)

    monkeypatch.setattr(compact_context, "record_context_view", observe)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *a, **kw: True)
    bad = {"content": ""} if first == "empty" else call("compact_context", {
        "working_note": "bad", "expected_view_revision": "unrelated"}, "bad")
    if first == "malformed":
        bad["tool_calls"][0]["function"]["arguments"] = "{"

    def resume(kwargs):
        prior["receipt"] = getattr(f.ctx, "_context_view_receipt", None)
        prior["pending"] = getattr(f.ctx, "_pending_compaction", None)
        if first != "empty":
            prior["result"] = next((m["content"] for m in kwargs["messages"] if m.get("tool_call_id") == "bad"), None)
        return call("compact_context", {"working_note": "Verified source retained.", "keep_unit_ids": []}, "good")

    f.run([call("read_file", {"path": "evidence.txt"}, "read"), bad, resume, {"content": "done"}])
    assert len(observed) == (3 if first == "empty" else 4)
    assert f.ctx._context_view_receipt["status"] == "applied"
    assert prior["receipt"] is None and prior["pending"] is None
    if first != "empty":
        expected = "mismatch" if first == "rejected" else "TOOL_ARG_ERROR"
        assert expected in str(prior["result"])


def test_real_source_drift_is_a_visible_materializer_refusal(main_loop):
    f = main_loop

    def stale(kwargs):
        seen = json.loads(next(m["content"] for m in kwargs["messages"] if m.get("tool_call_id") == "inspect"))
        next(m for m in f.ctx.messages if m.get("tool_call_id") == "read")["content"] = "Changed source"
        return call("compact_context", {"expected_view_revision": seen["view_revision"],
                    "working_note": "Old conclusion", "keep_unit_ids": []}, "stale")

    f.run([call("read_file", {"path": "evidence.txt"}, "read"),
           call("compact_context", {"inspect": True}, "inspect"), stale, {"content": "done"}])
    assert f.ctx._context_view_receipt["status"] == "binding_mismatch"
    assert f.ctx._context_view_receipt["checkpoint_ref"] is None
    after = f.inputs[-1]["messages"]
    assert any(m.get("tool_call_id") == "read" and m["content"] == "Changed source" for m in after)
    assert "binding_mismatch" in str(after) and "[Context view receipt]" in str(after)


def test_main_fit_reports_known_pressure_without_rejecting_useful_shrink(tmp_path, monkeypatch):
    from ouroboros import capability_evidence
    from ouroboros.context_budget import ContextReclaimRequest
    from ouroboros.loop_model_call import _measure_main_context_view

    monkeypatch.setattr(capability_evidence, "resolve_main_token_density", lambda *a, **kw: (1.0, "cold_estimate"))
    plan = _plan(preferred="max", window=100)
    observed = [*plan.messages_for("max"), {"role": "user", HOST_CONTEXT_KIND_KEY: OWNER_WORDS_KIND,
                                            "content": "Full owner requirement. " * 200},
                call("read_file", {}, "read"), {"role": "tool", "tool_call_id": "read", "content": "raw " * 2000}]
    request = ContextReclaimRequest("route", "round", context_compaction.context_reclaim_transcript_sha256(observed),
        "cold_estimate", 1.0, 0, working_note="I understood the source.",
        expected_view_revision=context_compaction.context_reclaim_transcript_sha256(observed), keep_unit_ids=())
    fit = lambda messages, tools: _measure_main_context_view(plan, messages, tools, "max", "high", "1")
    candidate, receipt = context_compaction.compact_tool_history_llm(  # the owner's row is typed at delivery
        observed, request=request, observed_messages=observed, tool_schemas=[], fit_candidate=fit,
        drive_root=tmp_path, task_id="large-main")
    assert receipt.status == "applied" and receipt.reclaimed_tokens > 0
    assert receipt.fit["accepted"] and receipt.fit["predicted_capacity_miss"]
    assert receipt.fit["strict_bound_proven"] is False
    assert candidate[:3] == observed[:3]  # the owner's words stay whole under keep_unit_ids=()
    legacy = [*observed[:2], {"role": "user", "content": observed[2]["content"]}, *observed[3:]]  # delivered untyped
    legacy_request = replace(request, transcript_sha256=context_compaction.context_reclaim_transcript_sha256(legacy),
                             expected_view_revision=context_compaction.context_reclaim_transcript_sha256(legacy))
    untyped, untyped_receipt = context_compaction.compact_tool_history_llm(
        legacy, request=legacy_request, observed_messages=legacy, tool_schemas=[], fit_candidate=fit,
        drive_root=tmp_path, task_id="large-main")
    assert untyped_receipt.status == "applied" and untyped[:2] == legacy[:2]
    assert untyped[2] != legacy[2]  # an untyped row is an addressable dialogue unit the mind may fold (3A)
    unknown = _measure_main_context_view(replace(plan, status="unknown"), candidate, [], "max", "high", "1")
    assert unknown["accepted"] and unknown["capacity_total_tokens"] is None
    unbound = _measure_main_context_view(None, candidate, [], "max", "high", "1")
    assert unbound["accepted"] and unbound["capacity_total_tokens"] is None
    assert unbound["estimated_input_tokens"] > 0 and unbound["strict_bound_proven"] is False


def test_standalone_main_without_route_plan_can_author_a_view(main_loop):
    f = main_loop
    f.ctx.context_fit_plan = None
    f.ctx.task_model_override = "openai::test-model"
    f.run([call("read_file", {"path": "evidence.txt"}, "read"),
           call("compact_context", {"working_note": "The source is retained.", "keep_unit_ids": []}, "compact"),
           {"content": "done"}])
    assert f.ctx._context_view_receipt["status"] == "applied"
    assert f.ctx._context_view_receipt["fit"]["capacity_total_tokens"] is None


@pytest.mark.parametrize("mode", ["nano", "low", "max"])
def test_main_schema_only_view_uses_the_active_envelope(main_loop, monkeypatch, mode):
    f = main_loop
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", mode)
    f.ctx.context_fit_plan = replace(f.ctx.context_fit_plan, preferred_mode=mode, initial_mode=mode,
        nano_projection=replace(f.ctx.context_fit_plan.max_projection, mode="nano"))
    f.messages = f.ctx.context_fit_plan.messages_for(mode)
    # A tool outside Nano's standing work set (``tool_policy.NANO_RESIDENT_SCHEMA_NAMES``) arrives only when named.
    f.run([call("compact_context", {"working_note": "", "schema_names": ["query_code"]}, "schemas"),
           {"content": "done"}])
    before = {s["function"]["name"] for s in f.inputs[0]["tools"]}
    after = {s["function"]["name"] for s in f.inputs[1]["tools"]}
    if mode == "nano":
        assert "query_code" not in before and "query_code" in after
        assert f.ctx._context_view_receipt["status"] == "applied"
        # Drop the actor-selected schema at a real route-fit boundary; its definition comes
        # back on the roomy route even though no earlier call used query_code.
        from ouroboros import provider_models
        from ouroboros.continuation_tools import capture_schema_choices
        from ouroboros.window_learning import route_schema_trials

        slot, resident = f.ctx, deepcopy(f.inputs[1]["tools"])
        assert "query_code" in capture_schema_choices(slot)["actor_loaded_tool_names"]
        monkeypatch.setitem(provider_models.PROVIDER_TOOL_SCHEMA_LIMITS, "openai", 1)
        messages = deepcopy(f.messages)
        cut = route_schema_trials(f.registry, messages, resident, "nano", "openai::test", False, reselect=True)("nano")
        cut.adopt(slot, resident, messages, by="route_rebind")
        assert "query_code" in cut.left_out
        back = route_schema_trials(f.registry, messages, resident, "nano", "anthropic::test", False, reselect=True)("nano")
        back.adopt(slot, resident, messages, by="route_rebind")
        assert {s["function"]["name"] for s in resident} == after
        assert any("Back in this request" in r["content"] and "query_code" in r["content"] for r in back.notice)
    else:
        assert before == after and f.ctx._context_view_receipt["status"] == "no_op"
    assert f.ctx._context_view_receipt["checkpoint_ref"] is None


def test_successful_fallback_owns_the_next_authored_view(main_loop, monkeypatch):
    import httpx
    from ouroboros import context

    f = main_loop
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai::alternate")
    monkeypatch.setattr(context, "_context_fit_route", lambda task, **kw: (
        {"model": task["model"], "provider": "openai"},
        SimpleNamespace(route_fp="fallback-route", status="confirmed", stale=False, window_tokens=900_000)))
    refused = httpx.HTTPStatusError("fixture refusal", request=httpx.Request("POST", "https://fixture.invalid"),
                                    response=httpx.Response(400, json={"error": {"message": "fixture refusal"}}))
    f.run([call("read_file", {"path": "evidence.txt"}, "read"), refused,
           call("compact_context", {"working_note": "The fallback retained the source.", "keep_unit_ids": []}, "compact"),
           {"content": "done"}])
    assert [row["model"] for row in f.inputs] == ["openai::test-model", "openai::test-model", "openai::alternate", "openai::alternate"]
    assert f.ctx._context_view_receipt["status"] == "applied"
    assert f.ctx._context_view_receipt["fit"]["route_fp"] == "fallback-route"
    assert "The fallback retained the source." in str(f.inputs[-1]["messages"])
    checkpoint = json.loads(read_actor_source_bytes(f.ctx.drive_root, "authored-main", f.ctx._context_view_receipt["checkpoint_ref"]))
    assert checkpoint["messages"] == f.inputs[2]["messages"]


def test_main_keeps_earlier_notes_under_empty_keep_and_merges_only_named_ones(main_loop):
    """The owner-visible case (d9b66195): a second fold with keep_unit_ids=[] keeps the first note, the work's
    goal with it; a later merge names both notes, the merged note and the receipt name them, and the
    address the merged note carries restores the goal's exact text."""
    f, seen = main_loop, {}
    goal = "Goal: a pair of elegant generalizable prompt fixes; no new framework."

    def accounts(messages):
        return [block["text"] for m in messages if isinstance(m.get("content"), list)
                for block in m["content"] if isinstance(block, dict) and block.get("_context_capsule")]

    def receipt(messages):
        row = [m["content"] for m in messages if str(m.get("content")).startswith("[Context view receipt]")][-1]
        return json.loads(row.split("\n", 1)[1])

    def merge(kwargs):
        inspected = json.loads(next(m["content"] for m in kwargs["messages"] if m.get("tool_call_id") == "inspect"))
        seen["notes"] = [row["unit_id"] for row in inspected["units"] if row["kind"] == "capsule"]
        return call("compact_context", {"working_note": "Merged: the goal stands; both reads agree.",
                                        "keep_unit_ids": [], "replace_note_ids": seen["notes"]}, "merge")

    def restore(kwargs):
        merged = next(text for text in accounts(kwargs["messages"]) if "Merged: the goal stands" in text)
        seen["address"] = json.loads(merged.partition("\n")[0].split("; replaced notes: ", 1)[1][:-1])
        first = seen["address"]["notes"][0]
        return call("compact_context", {"restore_unit_refs": [
            {"checkpoint_ref": seen["address"]["checkpoint_ref"], **first}]}, "restore")

    f.run([call("read_file", {"path": "evidence.txt"}, "read-1"),
           call("compact_context", {"working_note": goal, "keep_unit_ids": []}, "fold-1"),
           call("read_file", {"path": "evidence.txt"}, "read-2"),
           call("compact_context", {"working_note": "The second read agrees.", "keep_unit_ids": []}, "fold-2"),
           call("compact_context", {"inspect": True}, "inspect"), merge, restore, {"content": "done"}])
    kept = accounts(f.inputs[4]["messages"])
    assert [text.partition("\n")[2] for text in kept] == [goal, "The second read agrees."]
    assert kept[0] == accounts(f.inputs[2]["messages"])[0]  # the goal note, byte for byte
    assert "replaced_notes" not in receipt(f.inputs[4]["messages"])
    assert not any(m.get("tool_call_id") in ("read-1", "read-2") for m in f.inputs[4]["messages"])
    merged = accounts(f.inputs[6]["messages"])
    assert [text.partition("\n")[2] for text in merged] == ["Merged: the goal stands; both reads agree."]
    assert len(seen["notes"]) == 2 and [note["unit_id"] for note in seen["address"]["notes"]] == seen["notes"]
    replaced = receipt(f.inputs[6]["messages"])["replaced_notes"]
    assert [(note["unit_id"], note["first_line"]) for note in replaced["notes"]] == list(
        zip(seen["notes"], [goal, "The second read agrees."]))
    assert replaced["checkpoint_ref"] == seen["address"]["checkpoint_ref"]
    restored = [text for text in accounts(f.inputs[7]["messages"]) if text.startswith("[Historical source")]
    assert len(restored) == 1 and goal in restored[0]


def test_the_minds_turns_are_only_what_it_emitted(main_loop):
    """ARCHITECTURE §10 invariant 33, on the real loop: through a fold, a fold in a batch beside the words the model
    wrote, a named replace, a restore and the renewal seed of the result, every call-less ``assistant`` row of the
    transcript shows the visible text of a reply the scripted model returned (the one-space bridge of a strict local
    wire is that wire's alone, never the transcript's); the named open exception is the ``owner_dialogue`` receipt of
    an addressed send (``tools/owner_delivery.py``). Each note is the host's input row under its own label, and the
    fold's own call, in the request sent after it applied, keeps the note the model sent as its argument."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.context_compaction import _capsule_metadata
    from ouroboros.context_renewal import renewal_seed
    from ouroboros.loop_messages import _visible_round_text

    f, restored = main_loop, {}
    preamble = "Reading the evidence once more, then folding what it showed."
    first, second, merged = "The first read holds the conclusion.", "The reread agrees.", "Both reads agree."

    def fold(kwargs):
        inspected = json.loads(next(m["content"] for m in kwargs["messages"] if m.get("tool_call_id") == "inspect"))
        unit = next(unit for unit in inspected["units"] if unit["kind"] == "tool")
        restored.update(checkpoint_ref=inspected["restore_checkpoint"], unit_id=unit["unit_id"], raw_sha256=unit["raw_sha256"])
        return call("compact_context", {"working_note": first, "keep_unit_ids": []}, "fold-1")

    def batch(_kwargs):
        reread, folding = call("read_file", {"path": "evidence.txt"}, "reread"), call(
            "compact_context", {"working_note": second, "keep_unit_ids": []}, "fold-2")
        return {"role": "assistant", "content": preamble, "tool_calls": reread["tool_calls"] + folding["tool_calls"]}

    def replace(kwargs):
        inspected = json.loads(next(m["content"] for m in kwargs["messages"] if m.get("tool_call_id") == "inspect-2"))
        named = next(unit["unit_id"] for unit in inspected["units"] if unit.get("first_line") == first)
        return call("compact_context", {"working_note": merged, "replace_note_ids": [named]}, "merge")

    replies = [call("read_file", {"path": "evidence.txt"}, "read"), call("compact_context", {"inspect": True}, "inspect"),
               fold, batch, call("compact_context", {"inspect": True}, "inspect-2"), replace,
               lambda _kwargs: call("compact_context", {"restore_unit_refs": [restored]}, "restore"), {"content": "done"}]
    f.run(replies)
    spoken = {preamble, "done"}  # the visible words of every reply the model returned

    def mind_voiced(rows):
        return [row for row in rows if row.get("role") == "assistant" and not row.get("tool_calls")
                and row.get(HOST_CONTEXT_KIND_KEY) != "owner_dialogue"]

    views = [*(sent["messages"] for sent in f.inputs), f.ctx.messages, renewal_seed(f.ctx.messages)[0]]
    for rows in views:
        assert all(_visible_round_text(row.get("content")).strip() in spoken for row in mind_voiced(rows)), rows
    notes = [(row, meta) for row in f.ctx.messages if (meta := _capsule_metadata(row)[1]) and meta["authorship"] == "actor"]
    assert [row["content"][0]["text"].partition("\n")[2] for row, _ in notes] == [merged, second]  # merged in place
    assert all(row["role"] == "user" and len(row["content"]) == 1 and meta.get("written_at")
               and row["content"][0]["text"].startswith("[Self-authored working note, written ") for row, meta in notes)
    own = next(row for row in f.inputs[3]["messages"] if (row.get("tool_calls") or [{}])[0].get("id") == "fold-1")
    assert json.loads(own["tool_calls"][0]["function"]["arguments"])["working_note"] == first
    assert any(row.get("tool_call_id") == "restore" for row in f.ctx.messages) and preamble in json.dumps(f.ctx.messages)


def test_a_note_saved_as_my_turn_returns_as_input_after_its_queued_fold_settles(main_loop, tmp_path):
    """A work saved before notes returned as host rows resumes holding two notes as ``assistant`` rows (their old
    label) and a fold it queued on that very view, naming the first. The next request applies that fold on the view
    it was chosen on (the role change would move the note's positional id), then carries the second note as the host's
    input with its text and metadata unchanged (``context_renewal.notes_as_input``); a later fold can name it."""
    from ouroboros.tools.compact_context import _compact_context, record_context_view, view_notes
    from tests._working_notes import _note, _undated

    f = main_loop
    older, newer = (_undated(_note(tmp_path / name, text, name)) for name, text in (
        ("a", "First legacy finding."), ("b", "Second legacy finding.")))
    assert older["role"] == newer["role"] == "assistant"
    f.messages = [*f.messages, older, newer]
    record_context_view(f.ctx, f.messages, [])  # the saved work's last observed view
    named = next(note["id"] for note in view_notes(f.messages) if note["first_line"] == "First legacy finding.")
    assert "Working view requested" in _compact_context(f.ctx, working_note="The first finding stands.",
                                                        replace_note_ids=[named])
    receipts = []

    def name_the_other(kwargs):
        receipts.append(deepcopy(f.ctx._context_view_receipt))
        inspected = json.loads(next(m["content"] for m in kwargs["messages"] if m.get("tool_call_id") == "inspect"))
        unit = next(row["unit_id"] for row in inspected["units"] if row.get("first_line") == "Second legacy finding.")
        return call("compact_context", {"working_note": "Both findings stand.", "replace_note_ids": [unit]}, "merge")

    f.run([call("compact_context", {"inspect": True}, "inspect"), name_the_other, {"content": "done"}])
    block = lambda row: {k: v for k, v in row["content"][0].items() if k != "cache_control"}  # noqa: E731
    capsules = [row for row in f.inputs[0]["messages"] if isinstance(row.get("content"), list)
                and isinstance(row["content"][0], dict) and "_context_capsule" in row["content"][0]]
    assert receipts[0]["status"] == "applied" and receipts[0]["replaced_notes"]["notes"][0]["unit_id"] == named
    shown = {row["content"][0]["text"].partition("\n")[2]: row for row in capsules}
    assert set(shown) == {"The first finding stands.", "Second legacy finding."}
    assert all(row["role"] == "user" for row in capsules)
    assert block(shown["Second legacy finding."]) == newer["content"][0]  # same bytes, metadata and hash: role only
    assert shown["The first finding stands."]["content"][0]["text"].startswith("[Self-authored working note, written ")
    assert f.ctx._context_view_receipt["status"] == "applied"
    assert not any(row.get("content") and block(row) == newer["content"][0] for row in f.inputs[-1]["messages"]
                   if isinstance(row.get("content"), list) and isinstance(row["content"][0], dict))


def _plain(rows):
    """A request's rows as a provider's cache compares them: the host's cache marks and text-block wrapping aside."""
    def row(message):
        out = {key: value for key, value in message.items() if key != "cache_control"}
        content = out.get("content")
        if isinstance(content, list) and content and all(isinstance(b, dict) and set(b) - {"cache_control"} == {"type", "text"}
                                                         for b in content):
            out["content"] = "".join(block["text"] for block in content)
        return out
    return [row(message) for message in rows]


def test_two_full_folds_leave_the_start_and_the_first_folds_request_in_place(main_loop):
    """Test 1 of the cheap-folds order: a full fold leaves the request's start rows byte-identical and writes its note
    after them; its own call keeps the arguments the model sent, the note's exact text included; the next full fold
    leaves every row of the request sent after the first fold, up to its last row before the model's answer, as
    that request carried it, and writes its note after them."""
    from ouroboros.context_compaction import _capsule_metadata

    f = main_loop
    first_note, second_note = "The first read holds the conclusion.", "The second read agrees with the first."
    f.run([call("read_file", {"path": "evidence.txt"}, "read-1"),
           call("compact_context", {"working_note": first_note, "keep_unit_ids": []}, "fold-1"),
           call("read_file", {"path": "evidence.txt"}, "read-2"),
           call("compact_context", {"working_note": second_note, "keep_unit_ids": []}, "fold-2"),
           {"content": "done"}])
    start, after_first, after_second = (_plain(f.inputs[i]["messages"]) for i in (0, 2, 4))
    assert [row.get(HOST_CONTEXT_KIND_KEY) for row in start[2:]] == ["ouroboros_roster_snapshot", "ouroboros_context_facts"]
    notes = [(i, meta) for i, row in enumerate(after_first) if (meta := _capsule_metadata(row)[1])]
    (at, meta), = notes
    assert at == len(start) and after_first[:at] == start  # the start's host rows stand, the note follows them
    own = after_first[at + 1]
    assert own["tool_calls"][0]["id"] == "fold-1"
    assert json.loads(own["tool_calls"][0]["function"]["arguments"]) == {"working_note": first_note, "keep_unit_ids": []}
    assert after_first[at]["content"][0]["text"].endswith("\n" + first_note)
    assert after_second[:len(after_first)] == after_first  # that whole request stands, superseded facts included
    second = after_second[len(after_first)]
    assert _capsule_metadata(second)[1] and second["content"][0]["text"].endswith("\n" + second_note)


def _roster_after_a_change(monkeypatch):
    """A roster of twelve independent roots whose titles carry a version; ``bump`` changes it as a reply is produced."""
    from ouroboros import peer_roster

    state = {"v": 0}
    monkeypatch.setattr(peer_roster, "independent_roots", lambda _root: {"roots": [
        {"task_id": f"peer-{n}", "title": f"Peer work {n} at version {state['v']} " + "x" * 80, "project_id": "",
         "chat_id": 1, "status": "running"} for n in range(12)], "incomplete": False})

    def bump(reply):
        def produce(_kwargs):
            state["v"] += 1
            return reply
        return produce
    return bump


def _rosters(rows):
    return [i for i, row in enumerate(rows) if str(row.get(HOST_CONTEXT_KIND_KEY) or "").startswith("ouroboros_roster")]


def test_a_round_that_applies_a_fold_holds_a_changed_roster_back_one_round(main_loop, monkeypatch):
    """Three directions at the loop's seam: with the roster changed, the round that applies a fold appends no roster
    row and the next round appends it; a round without a fold appends it at once; when a fold is applied in two
    consecutive rounds, the first round appends no roster row and the second does."""
    from ouroboros.context_compaction import _capsule_metadata

    f, bump = main_loop, _roster_after_a_change(monkeypatch)
    read = lambda n: call("read_file", {"path": "evidence.txt"}, f"read-{n}")  # noqa: E731
    f.run([read(1), bump(call("compact_context", {"working_note": "N1 holds read one.", "keep_unit_ids": []}, "fold-1")),
           read(2), bump(read(3)),
           bump(call("compact_context", {"working_note": "N2 holds read three.", "fold_last_n": 1}, "fold-2")),
           bump(call("compact_context", {"working_note": "N3 holds the rest.", "keep_unit_ids": []}, "fold-3")),
           {"content": "done"}])
    requests = [_plain(f.inputs[i]["messages"]) for i in range(len(f.inputs))]

    def after_last_note(rows):
        return [i for i in _rosters(rows) if i > max(i for i, row in enumerate(rows) if _capsule_metadata(row)[1])]

    def calls_before(rows, ident):
        return next(i for i, row in enumerate(rows) if ident in {c["id"] for c in row.get("tool_calls") or ()})

    assert not after_last_note(requests[2]) and after_last_note(requests[3])  # held by fold-1, then appended
    assert max(_rosters(requests[4])) > calls_before(requests[4], "read-3")  # no fold: at once
    assert not after_last_note(requests[5])  # held by fold-2
    assert after_last_note(requests[6])  # fold-3 the next round: appended anyway (that fold then stands nothing)


def test_four_full_folds_with_a_changing_roster_keep_at_most_two_snapshots_and_each_request(main_loop, monkeypatch):
    """Over four full folds with a roster that changes before each, the view never holds more than two roster rows,
    and the request sent after each fold is a prefix of the request sent after the next."""
    f, bump = main_loop, _roster_after_a_change(monkeypatch)
    script = []
    for n in range(1, 5):
        script += [bump(call("read_file", {"path": "evidence.txt"}, f"read-{n}")),
                   call("compact_context", {"working_note": f"N{n} holds read {n}.", "keep_unit_ids": []}, f"fold-{n}")]
    f.run([*script, {"content": "done"}])
    requests = [_plain(f.inputs[i]["messages"]) for i in range(len(f.inputs))]
    assert max(len(_rosters(rows)) for rows in requests) <= 2, [len(_rosters(rows)) for rows in requests]
    folded = requests[2::2]
    assert len(folded) == 4 and all(later[:len(earlier)] == earlier for earlier, later in zip(folded, folded[1:]))


def test_six_consecutive_full_folds_with_a_changing_roster_deliver_it_and_never_pin_it(main_loop, monkeypatch):
    """Six full folds in six consecutive rounds, the roster changing before each: the changed roster reaches the view
    within one round every time, no roster row ever stands as a fold's own row (a fold whose round holds one leaves
    nothing standing), and after each fold the view holds at most two roster rows."""
    from ouroboros.tools.compact_context import standing_rows

    f, bump = main_loop, _roster_after_a_change(monkeypatch)
    f.run([call("read_file", {"path": "evidence.txt"}, "read-1"), *(bump(call(
        "compact_context", {"working_note": f"N{n} holds what came before.", "keep_unit_ids": []}, f"fold-{n}"))
        for n in range(1, 7)), {"content": "done"}])
    requests = [f.inputs[i]["messages"] for i in range(len(f.inputs))]
    def versions(rows):
        return {v for i in _rosters(rows) for v in range(8) if f"at version {v} " in str(rows[i].get("content"))}

    for r in range(2, len(requests) - 1):  # request r is built after reply r - 1 set version r - 1: it or the next
        assert max(versions(requests[r]) | versions(requests[r + 1])) >= r - 1, (r, versions(requests[r]))
    for rows in requests:
        standing = standing_rows(rows)
        assert not [i for i in _rosters(rows) if standing.get(i) is not None]
        assert len(_rosters(rows)) <= 2, [len(_rosters(r)) for r in requests]
