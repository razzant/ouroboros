"""The rolling working checkpoint stores each repeated element once: parts, manifest, exact restore."""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import evidence_packs as packs
from ouroboros import observability as obs
from ouroboros import working_checkpoint as wc
from ouroboros.observability import _json_bytes
from ouroboros.request_wire_contract import physical_candidate_bytes
from ouroboros.shared_values import SharedValueMissing, expand_order, token_digests
from ouroboros.task_results import write_task_result
from ouroboros.working_checkpoint_encoding import _list_working_parts
from tests._budget_pause_exact_helpers import _loop_ctx
from tests import _legacy_packs as legacy
from tests._cases import chosen_rows
from tests._source_store_helpers import delete_source

SECRET = "ghp_" + "abcdefghijklmnopqrstuvwxyz123456"


def _transcript(rounds: int, start: int = 0) -> list:
    messages = [{"role": "system", "content": "SYSTEM Ω " * 500}, {"role": "user", "content": "Inspect the project."}]
    for index in range(start, start + rounds):
        call = f"call_{index}"
        messages += [
            {"role": "assistant", "content": f"Round {index}", "tool_calls": [
                {"id": call, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"m{index}.py"})}}]},
            {"role": "tool", "tool_call_id": call, "content": f"File {index}: café / состояние / 😀\n" + "x" * 8000},
        ]
    return messages


def _state_fixture(root, task_id="pause-task", rounds=30):
    ctx, limit_ctx = _loop_ctx(root, task_id)
    limit_ctx.messages = _transcript(rounds)
    limit_ctx.llm_trace = {"tool_calls": [{"id": f"call_{i}", "name": "read_file", "status": "success", "result": "ok " * 50}
                                          for i in range(rounds)]}
    limit_ctx.tool_schemas = [{"type": "function", "function": {"name": f"t{i}", "parameters": {"type": "object"}}} for i in range(12)]
    ctx._owner_directives = [{"text": "keep the audit order", "msg_id": "m1"}, {"text": "cite the receipt", "msg_id": "m2"}]
    ctx._last_context_observation = {"messages": copy.deepcopy(limit_ctx.messages), "tool_schemas": copy.deepcopy(limit_ctx.tool_schemas)}
    limit_ctx.accumulated_usage["llm_call_refs"] = [{"call_id": f"llm_{i}", "manifest_ref": {"path": f"/x/{i}.json"}} for i in range(rounds)]
    return ctx, limit_ctx


def _files(root: pathlib.Path) -> dict:
    return {p: p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")}


def _manifest(root, task_id="pause-task", attempt=1) -> dict:
    prefix = f"working-a{attempt}"
    paths = obs.call_manifest_directory(root, task_id).glob(f"{prefix}*.json")
    for path in sorted(paths, key=lambda p: p.name == f"{prefix}.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest["task_id"], manifest["task_attempt"]) == (task_id, attempt):
            return manifest
    return {}


def _file(root, task_id="pause-task", attempt=1):
    return wc.checkpoint_path(root, task_id, attempt)


def _lose_part(root, digest, task_id="pause-task"):
    """Nothing holds the part any more: its row in the task's call container and any loose file are gone."""
    from ouroboros import task_source_store as tss

    name = obs.call_body_name(digest, "json")
    (root / "observability" / "blobs" / f"{name}.gz").unlink(missing_ok=True)
    delete_source(root, task_id, name, container_path=tss.call_container_path(root, task_id))


def _loose_part(root, digest, task_id="pause-task", *, keep_row=False):
    """The part moves from its row in the task's call container to a loose file (``keep_row``: a loose copy beside
    the row), so a read of it reaches the reader of one part, ``evidence_packs.blob_bytes``."""
    from ouroboros import task_source_store as tss

    ref = {"sha256": digest, "kind": "json", "encoding": "gzip"}
    obs.write_blob_bytes(root, obs.container_blob_bytes(root, ref, task_id=task_id))
    if not keep_row:
        delete_source(root, task_id, obs.call_body_name(digest, "json"),
                      container_path=tss.call_container_path(root, task_id))


def _damage_row(root, digest, task_id="pause-task", *, damage="digest"):
    """Replace one part's span; a foreign row is valid under its own hash, but not the requested one."""
    import contextlib
    import zlib

    from ouroboros import task_source_store as tss

    container, name = tss.call_container_path(root, task_id), obs.call_body_name(digest, "json")
    bad = b"!" + obs.container_blob_bytes(root, {"sha256": digest, "kind": "json", "encoding": "gzip"},
                                          task_id=task_id)[1:]
    bad = b'{"foreign":true}' if damage == "foreign" else bad
    sha, payload = hashlib.sha256(bad).hexdigest(), "not a BLOB" if damage == "text" else zlib.compress(bad, 1)
    with tss._container_lock(container):
        conn = tss._connect(container, create=False, drive_root=root)
        with contextlib.closing(conn), tss._rollback_on_error(conn):
            conn.execute("INSERT OR IGNORE INTO piece(sha256, raw_size, codec, payload) VALUES (?, ?, 'zlib', ?)",
                         (sha, len(bad), payload))
            conn.execute("DELETE FROM span WHERE rel_path = ?", (name,))
            conn.execute("INSERT INTO span(rel_path, seq, piece_sha) VALUES (?, 0, ?)", (name, sha))
            if damage == "foreign":
                conn.execute("UPDATE source SET sha256 = ?, size = ? WHERE rel_path = ?", (sha, len(bad), name))
    if damage == "foreign":
        assert sha != digest and tss.get_source_bytes(root, task_id, name, container_path=container) == bad


def _read_alone(patch):
    """The reader every body before #4507 ran: each position's part alone (``evidence_packs.blob_bytes``)."""
    patch.setattr(obs, "container_parts", lambda _root, _task, digests, **_kw: ({}, len(digests)))


@pytest.fixture(autouse=True)
def _clean():
    packs._READERS.clear()
    yield
    packs._READERS.clear()


def test_a_checkpoint_is_a_skeleton_over_cas_parts_listed_by_one_manifest_per_attempt(tmp_path):
    ctx, limit_ctx = _state_fixture(tmp_path)
    before = _files(tmp_path)
    assert wc.save_round(limit_ctx, "post_batch") is True
    written = {p: size for p, size in _files(tmp_path).items() if p not in before}
    data = _file(tmp_path).read_bytes()
    wrapper = json.loads(data)
    assert wrapper["format"] == wc.WORKING_SHARED_FORMAT and set(wrapper) == {"format", "state"}
    skeleton = wrapper["state"]
    assert skeleton["task_id"] == "pause-task", "the skeleton keeps every scalar fact inline"
    digests = set(token_digests(data))
    elements = (limit_ctx.messages + limit_ctx.tool_schemas + limit_ctx.llm_trace["tool_calls"] + ctx._owner_directives
                + limit_ctx.accumulated_usage["llm_call_refs"])
    expected = {hashlib.sha256(_json_bytes(e)).hexdigest() for e in elements}
    assert digests == expected, "messages, tool schemas, trace calls, directives, call refs and the observation copies"
    assert all(set(token_digests(json.dumps(skeleton["context_observations"]["_last_context_observation"]).encode()))
               <= expected for _ in [0]), "the observation's copies name the same parts as the state's own messages"
    manifest = _manifest(tmp_path)
    assert manifest["call_type"] == wc.WORKING_PARTS_CALL_TYPE and manifest["task_attempt"] == 1
    assert {p["sha256"] for p in manifest["shared_parts"]} == expected
    for part in manifest["shared_parts"]:
        raw = packs.blob_bytes(tmp_path, part)
        assert hashlib.sha256(raw).hexdigest() == part["sha256"] and raw == _json_bytes(json.loads(raw))
    stats = limit_ctx.accumulated_usage["working_checkpoint"]
    assert stats["parts_written"] == len(expected) and stats["last_bytes"] == len(data)
    assert stats["last_whole_bytes"] == len(wc.read_working(tmp_path, "pause-task", 1)[0])
    whole = json.dumps(wc.read_working(tmp_path, "pause-task", 1)[1], ensure_ascii=False).encode()
    assert len(data) * 10 < len(whole), f"the file is {len(data)} B for a {len(whole)} B state"
    assert sum(written.values()) <= len(whole) * 1.2, "the first save writes each element once plus the skeleton and the manifest"

    # The next boundary: one new tool result and one new trace call -> two parts, a tiny file, one manifest rewrite.
    limit_ctx.messages.append({"role": "tool", "tool_call_id": "call_29", "content": "done again"})
    limit_ctx.llm_trace["tool_calls"].append({"id": "call_30", "name": "read_file", "status": "success", "result": "late"})
    before = _files(tmp_path)
    assert wc.save_round(limit_ctx, "ready") is True
    written = {p: size for p, size in _files(tmp_path).items() if p not in before or before[p] != size}
    assert stats["parts_written"] == len(expected) + 2
    assert sum(written.values()) * 10 < stats["last_whole_bytes"], f"the second save wrote {sum(written.values())} B"
    assert len(_manifest(tmp_path)["shared_parts"]) == len(expected) + 2, "the manifest is the union of the attempt's parts"
    assert sorted(p.name for p in _file(tmp_path).parent.glob("working_checkpoint-a*")) == ["working_checkpoint-a1.json"]


def test_a_tasks_checkpoint_parts_live_in_its_private_call_container(tmp_path):
    _ctx, limit_ctx = _state_fixture(tmp_path)
    assert wc.save_round(limit_ctx, "post_batch") is True
    blobs = tmp_path / "observability" / "blobs"
    assert not blobs.exists() or not any(blobs.iterdir()), "no loose part file"
    manifest = _manifest(tmp_path)
    assert manifest["shared_parts"]
    for part in manifest["shared_parts"]:
        assert part["task_id"] == "pause-task"
        raw = obs.container_blob_bytes(tmp_path, part)
        assert hashlib.sha256(raw).hexdigest() == part["sha256"] and raw == _json_bytes(json.loads(raw))


@pytest.mark.parametrize("tasks", [("report", "report_"), ("report_", "report")])
def test_checkpoints_in_a_shared_call_directory_recover_each_tasks_own_parts(tmp_path, tasks):
    first, second = tasks
    assert obs.call_manifest_directory(tmp_path, first) == obs.call_manifest_directory(tmp_path, second)
    for tid in tasks:
        _, ctx = _state_fixture(tmp_path, tid, rounds=4)
        assert wc.save_round(ctx, "post_batch")
    for tid in tasks:
        _, state = wc.read_working(tmp_path, tid, 1)
        assert state["task_id"] == tid and state["messages"] == _transcript(4)
        manifest = _manifest(tmp_path, tid)
        assert manifest["task_id"] == tid and manifest["shared_parts"]
        assert all(ref["task_id"] == tid for ref in manifest["shared_parts"])
    assert _manifest(tmp_path, first)["call_id"] != _manifest(tmp_path, second)["call_id"]


def test_legacy_working_parts_seed_binds_the_exact_identity_on_a_case_insensitive_address(tmp_path, monkeypatch):
    directory = obs.call_manifest_directory
    monkeypatch.setattr(obs, "call_manifest_directory", lambda root, tid: directory(root, tid.lower()))
    one, two = "Report", "report"
    ctx1, _ = _state_fixture(tmp_path, one, rounds=1)
    ctx2, _ = _state_fixture(tmp_path, two, rounds=1)
    raw1, raw2 = b'{"proof":1}', b'{"proof":2}'
    p1, p2 = hashlib.sha256(raw1).hexdigest(), hashlib.sha256(raw2).hexdigest()
    mine = obs.write_parts(tmp_path, {p1: raw1}, task_id=one)[p1]
    foreign = {**mine, "sha256": p2, "task_id": two}
    legacy_ref = obs.write_call_manifest(tmp_path, task_id=one, call_id="working-a1", manifest={
        "call_type": wc.WORKING_PARTS_CALL_TYPE, "task_attempt": 1, "shared_parts": [mine, foreign]})
    old_path = pathlib.Path(legacy_ref["path"])
    old = old_path.read_bytes()
    assert _list_working_parts(ctx2, tmp_path, {p1: raw1}) == 1
    assert _list_working_parts(ctx1, tmp_path, {p1: raw1, p2: raw2}) == 1  # own old ref reused, foreign one replaced
    assert old_path.read_bytes() == old  # neither writer changes the legacy archive
    assert {ref["sha256"]: ref["task_id"] for ref in _manifest(tmp_path, one)["shared_parts"]} == {p1: one, p2: one}
    assert _manifest(tmp_path, one)["call_id"] != _manifest(tmp_path, two)["call_id"]
    rejoined, _ = _state_fixture(tmp_path, one, rounds=1)
    assert _list_working_parts(rejoined, tmp_path, {p1: raw1, p2: raw2}) == 0


def test_a_checkpoint_expands_without_a_task_hint_from_the_task_its_state_names(tmp_path):
    _ctx, limit_ctx = _state_fixture(tmp_path)
    assert wc.save_round(limit_ctx, "post_batch") is True
    document = json.loads(_file(tmp_path).read_bytes())
    assert document["format"] == wc.WORKING_SHARED_FORMAT and document["state"]["task_id"] == "pause-task"
    expected = wc.read_working(tmp_path, "pause-task", 1)[1]
    assert wc.expand_working(tmp_path, document) == expected, "an unhinted expand reads the container its state names"


@pytest.mark.parametrize("boundary", chosen_rows([*wc.BOUNDARIES, wc.RESUMED], 0, 2, 4))
def test_restore_at_every_boundary_yields_the_same_continuation_state(tmp_path, boundary):
    from ouroboros.owner_wait import continuation_state

    ctx, limit_ctx = _state_fixture(tmp_path, rounds=8)
    write_task_result(tmp_path, "pause-task", "running")
    expected = json.loads(json.dumps(continuation_state(
        ctx, limit_ctx.messages, limit_ctx.llm_trace,
        {k: v for k, v in limit_ctx.accumulated_usage.items() if k not in wc._TRANSIENT_USAGE},
        limit_ctx.round_idx, limit_ctx.tool_schemas, set(limit_ctx.owner_msg_seen)), ensure_ascii=False))
    if boundary == wc.RESUMED:
        expected["context_start"] = ["unknown", ""]  # this legacy continuation carried no original-start fact
        wc.save_resumed(limit_ctx.tools, {"round_idx": 4, "tool_schemas": limit_ctx.tool_schemas,
                                          "resume_point": {"budget_tail": "tool"}, "context_model_role": ""},
                        limit_ctx.messages, limit_ctx.llm_trace, limit_ctx.accumulated_usage, limit_ctx.owner_msg_seen)
    else:
        assert wc.save_round(limit_ctx, boundary) is True
    data, state = wc.read_working(tmp_path, "pause-task", 1)
    assert state["working"]["boundary"] == boundary
    restored = {k: v for k, v in state.items() if k != "working"}
    expected.pop("usage")  # the writer adds its own counters there
    restored.pop("usage")
    assert restored == expected, "value equality of the whole continuation state"
    assert physical_candidate_bytes({"messages": state["messages"], "tools": state["tool_schemas"]}) == \
        physical_candidate_bytes({"messages": limit_ctx.messages, "tools": limit_ctx.tool_schemas})
    assert json.loads(data) == state and b'"$shared"' not in data, "the frozen bytes are whole: no token survives expansion"
    # The recovery freezes the expanded state; the consumer loads it without the CAS.
    task: dict = {"id": "pause-task"}
    assert wc.attach_recovery(tmp_path, task, source_task_id="pause-task", from_attempt=1, cause="worker_crash")
    from ouroboros.artifacts import read_actor_source_bytes

    frozen = read_actor_source_bytes(tmp_path, "pause-task", task["_working_recovery"]["source_ref"])
    assert frozen == data and json.loads(frozen)["messages"] == limit_ctx.messages
    for part in _manifest(tmp_path)["shared_parts"]:
        _lose_part(tmp_path, part["sha256"])
    consumer = SimpleNamespace(task_id="pause-task", task_attempt=2, drive_root=tmp_path, budget_drive_root=tmp_path)
    loaded = wc.load_recovery(consumer, task["_working_recovery"])
    assert loaded["messages"] == limit_ctx.messages and loaded["trace"] == limit_ctx.llm_trace


def test_private_opaque_and_foreign_elements_stay_inline(tmp_path):
    ctx, limit_ctx = _state_fixture(tmp_path, rounds=3)
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY

    secret_row = {"role": "tool", "tool_call_id": "call_s", "content": f"api_key={SECRET}"}
    receipt_row = {"role": "assistant", "content": "native", ANTHROPIC_NATIVE_RECEIPT_KEY: {"content_json": "[]"}}
    opaque_row = {"role": "tool", "tool_call_id": "call_o", "content": "x", "handle": object()}
    limit_ctx.messages += [secret_row, receipt_row, opaque_row]
    assert wc.save_round(limit_ctx, "post_batch") is True
    data = _file(tmp_path).read_bytes()
    skeleton = json.loads(data)["state"]
    inline = [row for row in skeleton["messages"] if "$shared" not in row]
    assert [row.get("tool_call_id") or row.get("content") for row in inline] == ["call_s", "native", "call_o"]
    assert SECRET.encode() in data and SECRET not in "".join(
        packs.blob_bytes(tmp_path, p).decode() for p in _manifest(tmp_path)["shared_parts"]), "no secret enters the CAS"
    assert inline[2]["handle"] == {"__unserializable__": "object"}
    _data, state = wc.read_working(tmp_path, "pause-task", 1)
    assert state["messages"][-3] == secret_row and state["messages"][-2] == receipt_row
    assert state["working"]["opaque_values"] == ["object"]
    # A token-shaped dict inside an element is data inside its part; one at a dict position outside every
    # element would make expansion ambiguous, so that state is written whole, and both read back exactly.
    limit_ctx.messages.append({"role": "user", "content": {"$shared": "a" * 64}})
    assert wc.save_round(limit_ctx, "ready") is True
    assert json.loads(_file(tmp_path).read_bytes())["format"] == wc.WORKING_SHARED_FORMAT
    assert wc.read_working(tmp_path, "pause-task", 1)[1]["messages"][-1]["content"] == {"$shared": "a" * 64}
    limit_ctx.accumulated_usage["odd"] = {"$shared": "b" * 64}
    limit_ctx.messages.append({"role": "user", "content": "again"})
    assert wc.save_round(limit_ctx, "ready") is True
    plain = json.loads(_file(tmp_path).read_bytes())
    assert plain.get("format") is None and plain["task_id"] == "pause-task" and plain["usage"]["odd"] == {"$shared": "b" * 64}
    assert wc.read_working(tmp_path, "pause-task", 1)[1]["messages"][-1] == {"role": "user", "content": "again"}


def test_the_whole_length_is_its_segments_without_hashing_the_state(tmp_path, monkeypatch):
    """``last_whole_bytes`` sums the segments: a part the observation's copies repeat counts at each place, a private
    or opaque element inside the skeleton; it equals the old whole digest's length and the expanded bytes, also
    for a state written whole, and no save hashes the whole state."""
    from ouroboros import shared_values

    produced, real_tokenize, real_digest = [], shared_values.tokenize, shared_values.Tokenized.whole_digest

    def tokenize(*args, **kwargs):
        produced.append(real_tokenize(*args, **kwargs))
        return produced[-1]

    monkeypatch.setattr(shared_values, "tokenize", tokenize)
    monkeypatch.setattr(shared_values.Tokenized, "whole_digest", lambda _self: pytest.fail("a save hashed the whole state"))
    ctx, limit_ctx = _state_fixture(tmp_path)
    stats = limit_ctx.accumulated_usage.setdefault("working_checkpoint", {"saves": 0, "max_bytes": 0, "encode_ms": 0.0,
                                                                          "write_ms": 0.0, "parts_written": 0})
    private = [{"role": "tool", "tool_call_id": "call_s", "content": f"api_key={SECRET}"},
               {"role": "tool", "tool_call_id": "call_o", "content": "x", "handle": object()}]
    for change in (lambda: None, lambda: limit_ctx.messages.extend(private),
                   lambda: limit_ctx.accumulated_usage.update(odd={"$shared": "b" * 64})):  # the last is written whole
        change()
        assert wc.save_round(limit_ctx, "post_batch") is True
        assert stats["last_whole_bytes"] == len(wc.read_working(tmp_path, "pause-task", 1)[0])
        assert stats["last_whole_bytes"] == (real_digest(produced[-1])[1] if produced[-1] else stats["last_bytes"])
    assert len(produced[0].parts) < produced[0].shared, "the observation's copies repeat parts"
    assert produced[-1] is None and json.loads(_file(tmp_path).read_bytes()).get("format") is None


def test_the_checkpoint_and_the_request_records_share_each_parts_redaction_fact(tmp_path):
    """A part the round's request records already worked out is not scanned again by the checkpoint (and the other
    way round): one fact per bytes per task (``observability.task_parts``). What the checkpoint skips is exactly
    what the request scanned; a secret-bearing message stays inline whichever met it first."""
    from ouroboros.context_timing import measured_sections, section_spans

    def scanned(work) -> int:
        with measured_sections():
            work()
            return section_spans()["work"].get("secret_scan", 0)

    ctx, limit_ctx = _state_fixture(tmp_path, rounds=4)
    limit_ctx.messages.append({"role": "tool", "tool_call_id": "call_s", "content": f"api_key={SECRET}"})
    request = {"messages": limit_ctx.messages, "send_messages": limit_ctx.messages, "tools": limit_ctx.tool_schemas}
    obs._TASK_PARTS.clear()
    by_request = scanned(lambda: obs.persist_call(tmp_path, task_id="pause-task", call_id="llm_1_request",
                                                  call_type="llm_request", payload=request))
    after_request = scanned(lambda: wc.save_round(limit_ctx, "post_batch"))
    obs._TASK_PARTS.clear()
    alone = scanned(lambda: wc.save_round(limit_ctx, "post_batch"))
    assert by_request > 0 and alone - after_request == by_request
    inline = [row for row in json.loads(_file(tmp_path).read_bytes())["state"]["messages"] if "$shared" not in row]
    assert [row.get("tool_call_id") for row in inline] == ["call_s"]


def test_the_manifest_union_survives_a_resume_in_a_new_process_and_a_dropped_element_stays_listed(tmp_path):
    ctx, limit_ctx = _state_fixture(tmp_path, rounds=4)
    assert wc.save_round(limit_ctx, "post_batch") is True
    first = {p["sha256"] for p in _manifest(tmp_path)["shared_parts"]}
    created = _manifest(tmp_path)["created_at"]
    # Compaction replaces the transcript: the new process (fresh ctx memo) lists only what is new, keeps the old.
    ctx2, limit2 = _state_fixture(tmp_path, rounds=4)
    limit2.messages = [limit2.messages[0], {"role": "assistant", "content": "[compacted] rounds 0-3"}] + _transcript(1, start=50)[2:]
    ctx2._last_context_observation = {"messages": copy.deepcopy(limit2.messages), "tool_schemas": []}
    assert wc.save_round(limit2, "ready") is True
    manifest = _manifest(tmp_path)
    listed = {p["sha256"] for p in manifest["shared_parts"]}
    assert first < listed and manifest["created_at"] == created, "a part an earlier state named stays listed; the manifest keeps its birth"
    dropped = first - set(token_digests(_file(tmp_path).read_bytes()))
    assert dropped, "the compacted transcript no longer names the old rounds"
    parts = {p["sha256"]: p for p in manifest["shared_parts"]}
    for digest in dropped:  # still reachable: listed by the attempt's manifest, kept with the task's call bodies
        assert hashlib.sha256(packs.blob_bytes(tmp_path, parts[digest])).hexdigest() == digest
    assert set(token_digests(_file(tmp_path).read_bytes())) <= listed
    assert {sha for _kind, sha, _size in legacy._manifest_refs(tmp_path, "pause-task")} == listed, "the packer's walk sees every part"


@pytest.mark.parametrize("failure", ["part", "manifest"])
def test_a_manifest_write_that_failed_is_written_by_the_same_contexts_next_save(tmp_path, monkeypatch, failure):
    """A part counts as listed only once a manifest naming it landed: the save that retries after a failed
    manifest write (``save_or_log``'s next boundary, ``_hold_until``'s next try) lists it before its file names it.
    A part write fails only when the call container and its loose fallback both refuse it."""
    import sqlite3

    from ouroboros import platform_file_rename
    from ouroboros import task_source_store as tss

    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=4)
    real, calls = obs.write_call_manifest, []
    place, put = platform_file_rename.place_content, tss.put_sources
    part_attempts = []

    def part_fails_once(source, target, held):
        part_attempts.append(target)
        if failure == "part" and len(part_attempts) == 1:
            raise OSError("the disk refused a part")
        return place(source, target, held)

    def container_refuses_first(*args, **kwargs):
        if failure == "part" and not part_attempts:
            raise sqlite3.OperationalError("disk I/O error")
        return put(*args, **kwargs)

    def fails_once(*args, **kwargs):
        calls.append(kwargs.get("call_id"))
        if failure == "manifest" and len(calls) == 1:
            raise OSError("the disk refused the manifest")
        return real(*args, **kwargs)

    monkeypatch.setattr(obs, "write_call_manifest", fails_once)
    monkeypatch.setattr(platform_file_rename, "place_content", part_fails_once)
    monkeypatch.setattr(tss, "put_sources", container_refuses_first)
    with pytest.raises(OSError):
        wc.save_round(limit_ctx, "post_batch")
    assert not _file(tmp_path).exists() and _manifest(tmp_path) == {}, "no file names a part no manifest lists"
    assert wc.save_round(limit_ctx, "post_batch") is True
    named = set(token_digests(_file(tmp_path).read_bytes()))
    listed = {p["sha256"] for p in _manifest(tmp_path)["shared_parts"]}
    assert calls == ([_manifest(tmp_path)["call_id"]] * (2 if failure == "manifest" else 1)) and named and named <= listed
    assert {sha for _kind, sha, _size in legacy._manifest_refs(tmp_path, "pause-task")} == listed, "the packer's walk sees every part"


def freezes_the_file_itself(monkeypatch):
    """The recovery writer of a later body (#4507): the frozen copy is the rolling file, its parts where they are."""
    def the_file(root, task_id, attempt, **_options):
        path = wc.checkpoint_path(root, task_id, attempt)
        data = path.read_bytes() if path.exists() else b""
        return data, json.loads(data)["state"] if data else {}

    monkeypatch.setattr(wc, "_recovery_bytes", the_file)


def test_a_later_bodys_copy_of_the_file_itself_continues_the_same_state(tmp_path, monkeypatch):
    """#4507, what a rollback meets: the copy names the task's parts. The start reads the same state out of it as out of
    this body's expanded copy, and the queue's check of it opens none of them."""
    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=8)
    write_task_result(tmp_path, "pause-task", "running")
    assert wc.save_round(limit_ctx, "post_batch") is True
    expanded = {"id": "pause-task", "_attempt": 2}
    assert wc.attach_recovery(tmp_path, expanded, source_task_id="pause-task", from_attempt=1, cause="restart")
    freezes_the_file_itself(monkeypatch)
    later = {"id": "pause-task", "_attempt": 2}
    assert wc.attach_recovery(tmp_path, later, source_task_id="pause-task", from_attempt=1, cause="restart")
    consumer = SimpleNamespace(task_id="pause-task", task_attempt=2, drive_root=tmp_path, budget_drive_root=tmp_path)
    states = [wc.load_recovery(consumer, task["_working_recovery"]) for task in (expanded, later)]
    refs = [state.pop("_working_handoff").pop("source_ref") for state in states]
    assert refs[1]["size"] == _file(tmp_path).stat().st_size < refs[0]["size"]
    assert json.dumps(states[1], ensure_ascii=False) == json.dumps(states[0], ensure_ascii=False)
    assert states[1]["messages"] == limit_ctx.messages and states[1]["trace"] == limit_ctx.llm_trace
    monkeypatch.setattr(wc, "expand_working", lambda *_a, **_k: pytest.fail("the queue opened a part"))
    assert wc.recovery_source_for_task(tmp_path, later)["task_attempt"] == 1
    assert not wc.recovery_source_for_task(tmp_path, {**later, "_attempt": 3})


def test_an_older_body_refuses_the_shared_form_typed_and_a_missing_part_is_typed(tmp_path):
    ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    write_task_result(tmp_path, "pause-task", "running")
    assert wc.save_round(limit_ctx, "candidate") is True
    data = _file(tmp_path).read_bytes()

    def older_read_working(root, task_id, attempt):  # the reader every body before this change ran
        state = json.loads(wc.checkpoint_path(root, task_id, attempt).read_bytes().decode("utf-8"))
        if (not isinstance(state, dict) or state.get("task_id") != str(task_id)
                or int(state.get("task_attempt") or 0) != int(attempt) or not isinstance(state.get("working"), dict)):
            raise ValueError("working checkpoint identity mismatch")
        return data, state

    with pytest.raises(ValueError, match="identity mismatch"):
        older_read_working(tmp_path, "pause-task", 1)
    # This body: a part nothing holds is a typed refusal; recovery keeps the original-prompt path, the file stays.
    part = _manifest(tmp_path)["shared_parts"][0]
    _lose_part(tmp_path, part["sha256"])
    with pytest.raises(SharedValueMissing, match=part["sha256"]):
        wc.read_working(tmp_path, "pause-task", 1)
    task: dict = {"id": "pause-task"}
    assert not wc.attach_recovery(tmp_path, task, source_task_id="pause-task", from_attempt=1, cause="worker_crash")
    assert "_working_recovery" not in task and _file(tmp_path).read_bytes() == data
    # A plain state written by an older body still reads.
    _file(tmp_path).write_bytes(json.dumps(
        {"task_id": "pause-task", "task_attempt": 1, "working": {"boundary": "ready", "seq": 1}, "messages": []}).encode())
    assert wc.read_working(tmp_path, "pause-task", 1)[1]["messages"] == []



def test_a_part_that_cannot_be_located_now_is_never_missing_and_each_read_names_the_task(tmp_path, monkeypatch):
    """A part read alone (its row gone from the call container) names the checkpoint's task, the packs reader's
    cost hint. A part whose bytes cannot be
    located now (``EvidenceUnavailable``: the packs catalog cannot answer) is no missing part: the read raises
    it, never ``SharedValueMissing`` (kept for a part nothing holds, the test above), the rolling file stays,
    and the same state reads once the part can be located."""
    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    write_task_result(tmp_path, "pause-task", "running")
    assert wc.save_round(limit_ctx, "candidate") is True
    data, part = _file(tmp_path).read_bytes(), _manifest(tmp_path)["shared_parts"][0]
    _loose_part(tmp_path, part["sha256"])
    real, tasks = packs.blob_bytes, []

    def unlocatable(root, ref, **kwargs):
        tasks.append(kwargs.get("task_id"))
        if ref.get("sha256") == part["sha256"]:
            raise packs.EvidenceUnavailable("evidence_unavailable: the packs catalog cannot answer now", reason="busy")
        return real(root, ref, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(packs, "blob_bytes", unlocatable)
        with pytest.raises(packs.EvidenceUnavailable):
            wc.read_working(tmp_path, "pause-task", 1)
    assert tasks and set(tasks) == {"pause-task"}, tasks
    assert _file(tmp_path).read_bytes() == data
    assert wc.read_working(tmp_path, "pause-task", 1)[1]["task_id"] == "pause-task"


@pytest.mark.parametrize("reason", ["busy", "damaged"])
def test_either_unavailable_reason_keeps_the_exact_digest_and_a_missing_part_does_not(tmp_path, monkeypatch, reason):
    """#3814: ``busy`` (the index is held) and ``damaged`` (it awaits the packing pass's rebuild) both mean only that
    no place can be learned now. A retaining recovery keeps the rolling file's exact digest and no source, never
    a fresh start or a lost part; a crash retry defers instead. A part nothing holds stays ``SharedValueMissing``."""
    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    write_task_result(tmp_path, "pause-task", "running")
    assert wc.save_round(limit_ctx, "post_batch") is True
    data, part = _file(tmp_path).read_bytes(), _manifest(tmp_path)["shared_parts"][0]
    _loose_part(tmp_path, part["sha256"])  # read alone, where the index is asked
    real = packs.blob_bytes

    def unlocatable(root, ref, **kwargs):
        if ref.get("sha256") == part["sha256"]:
            raise packs.EvidenceUnavailable("evidence_unavailable: the index cannot answer now", reason=reason)
        return real(root, ref, **kwargs)

    retained, deferred = {"id": "pause-task"}, {"id": "pause-task"}
    with monkeypatch.context() as unanswering:
        unanswering.setattr(packs, "blob_bytes", unlocatable)
        assert wc.attach_recovery(tmp_path, retained, source_task_id="pause-task", from_attempt=1, cause="restart",
                                  retain_unavailable=True)
        with pytest.raises(packs.EvidenceUnavailable):
            wc.attach_recovery(tmp_path, deferred, source_task_id="pause-task", from_attempt=1, cause="worker_crash",
                               defer_unavailable=True)
    handoff = retained["_working_recovery"]
    assert handoff["pending_rolling_sha256"] == hashlib.sha256(data).hexdigest() and "source_ref" not in handoff
    assert "_working_recovery" not in deferred and _file(tmp_path).read_bytes() == data
    _lose_part(tmp_path, part["sha256"])  # now nothing holds it
    with pytest.raises(SharedValueMissing, match=part["sha256"]):
        wc.read_working(tmp_path, "pause-task", 1, retain_unavailable=True)

@pytest.mark.parametrize("failure", ["gzip_eof", "missing", "destination"])
def test_recovery_classifies_the_source_before_publishing(tmp_path, monkeypatch, failure):
    from ouroboros import artifacts

    _, limit = _state_fixture(tmp_path, rounds=1)
    write_task_result(tmp_path, "pause-task", "running")
    assert wc.save_round(limit, "post_batch")
    _loose_part(tmp_path, _manifest(tmp_path)["shared_parts"][0]["sha256"])  # read alone: the failing reader's
    raw = _file(tmp_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    def fail(*args, **kwargs):
        if failure == "gzip_eof":
            raise EOFError("incomplete fixture member")
        raise FileNotFoundError("fixture")

    if failure == "destination":
        monkeypatch.setattr(artifacts, "store_actor_source_bytes", fail)
        expected = FileNotFoundError
    else:
        monkeypatch.setattr(packs, "blob_bytes", fail)
        expected = wc.InvalidWorkingCheckpoint
    with pytest.raises(expected):
        wc.prepare_recovery(tmp_path, "pause-task", from_attempt=1, cause="worker_crash", expected_sha256=digest)
    if failure == "destination":
        # Initial read succeeded; a write failure does not invent an outstanding archive lookup at boot.
        with pytest.raises(FileNotFoundError):
            wc.prepare_recovery(tmp_path, "pause-task", from_attempt=1, cause="restart", retain_unavailable=True)
    assert _file(tmp_path).read_bytes() == raw


def test_parts_come_from_the_call_container_a_bounded_group_at_a_time(tmp_path, monkeypatch):
    """#4507: reading each position's part alone cost a cold open of the call container (after two file misses), so
    a boot over thousands of parts took minutes. One open now reads up to 256 positions, repeats included; the state
    is the one the reader of one part gives, each repeated element its own object."""
    from ouroboros import task_source_store as tss

    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=60)
    assert wc.save_round(limit_ctx, "post_batch") is True
    order = list(expand_order(json.loads(_file(tmp_path).read_bytes())["state"]))
    groups = -(-len(order) // 256)
    assert groups > 1 and len(set(order)) < len(order)
    container, connect, opened = tss.call_container_path(tmp_path, "pause-task"), tss._connect, []
    monkeypatch.setattr(tss, "_connect", lambda *a, **k: opened.append(pathlib.Path(a[0])) or connect(*a, **k))
    alone, read_alone = packs.blob_bytes, []
    monkeypatch.setattr(packs, "blob_bytes", lambda *a, **k: read_alone.append(a[1]["sha256"]) or alone(*a, **k))
    data, state = wc.read_working(tmp_path, "pause-task", 1)
    assert opened.count(container) == groups and not read_alone and state["messages"] == limit_ctx.messages
    seen = state["context_observations"]["_last_context_observation"]["messages"]
    assert seen == state["messages"] and not any(a is b for a, b in zip(seen, state["messages"]))
    with monkeypatch.context() as patch:
        _read_alone(patch)
        assert wc.read_working(tmp_path, "pause-task", 1) == (data, state)
    assert read_alone == order and opened.count(container) == groups + len(order), "the cost this replaced"
    # The group read itself: verified bytes by digest, an absent row as None, a byte bound past the first part.
    first, second = order[0], next(digest for digest in order if digest != order[0])
    raw = {d: obs.container_blob_bytes(tmp_path, {"sha256": d, "kind": "json", "encoding": "gzip"},
                                       task_id="pause-task") for d in (first, second)}
    assert obs.container_parts(tmp_path, "pause-task", [first, first, second]) == (raw, 3)
    total = len(raw[first]) + len(raw[second])
    assert obs.container_parts(tmp_path, "pause-task", [first, first, second], limit=total) == (raw, 3)
    assert obs.container_parts(tmp_path, "pause-task", [first, first, second], limit=total - 1) == ({first: raw[first]}, 2)
    assert obs.container_parts(tmp_path, "pause-task", [first, first, second], limit=1) == ({first: raw[first]}, 2)
    assert obs.container_parts(tmp_path, "pause-task", ["0" * 64, first]) == ({"0" * 64: None, first: raw[first]}, 2)
    assert obs.container_parts(tmp_path, "llm", [first]) == ({}, 1), "a taskless scope has no call container"


@pytest.mark.parametrize("case, damage", [("loose", None), ("beside_loose", "digest"), ("then_missing", "digest"),
                                          ("missing", None), ("beside_loose", "text"), ("then_missing", "text"),
                                          ("missing", "text"), ("beside_loose", "foreign")])
def test_a_part_the_group_leaves_unanswered_is_read_alone_with_the_same_outcome(tmp_path, monkeypatch, case, damage):
    """A part without its row, or whose row fails verification, is read alone at its own position: a loose copy
    answers it, and a failure is the one the reader of one part raises there, before any later part's."""
    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    assert wc.save_round(limit_ctx, "post_batch") is True
    sizes = {part["sha256"]: part["size"] for part in _manifest(tmp_path)["shared_parts"]}
    small = [d for d in dict.fromkeys(expand_order(json.loads(_file(tmp_path).read_bytes())["state"]))
             if sizes[d] < 1000]
    early, late = small[0], small[-1]
    expected = wc.read_working(tmp_path, "pause-task", 1)
    if case == "missing":
        _lose_part(tmp_path, early)
    elif case == "loose":
        _loose_part(tmp_path, early)
    elif case == "beside_loose":
        _loose_part(tmp_path, early, keep_row=True)
    else:
        _lose_part(tmp_path, late)
    if damage:
        _damage_row(tmp_path, late if case == "missing" else early, damage=damage)

    def outcome():
        packs._READERS.clear()
        try:
            return wc.read_working(tmp_path, "pause-task", 1)
        except Exception as exc:
            return type(exc).__name__, str(exc)

    grouped = outcome()
    with monkeypatch.context() as patch:
        _read_alone(patch)
        assert outcome() == grouped
    if case in ("loose", "beside_loose"):
        assert grouped == expected
    else:
        assert early in grouped[1] and late not in grouped[1], grouped


def test_a_busy_call_container_never_delays_a_part_its_loose_copy_holds(tmp_path):
    """The group read never waits: while another thread holds the container, each part is read alone, here from
    its loose copy, before that thread lets go."""
    import threading

    from ouroboros import task_source_store as tss

    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    assert wc.save_round(limit_ctx, "post_batch") is True
    expected = wc.read_working(tmp_path, "pause-task", 1)
    for part in _manifest(tmp_path)["shared_parts"]:
        _loose_part(tmp_path, part["sha256"], keep_row=True)
    held, release, waited = threading.Event(), threading.Event(), []

    def holder():
        with tss._db_lock(tss.call_container_path(tmp_path, "pause-task")):
            held.set()
            waited.append(release.wait(10))

    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    assert held.wait(10)
    try:
        assert wc.read_working(tmp_path, "pause-task", 1) == expected
    finally:
        release.set()
        thread.join(10)
    assert waited == [True], "the read finished while the container was held"


@pytest.mark.parametrize("reaping", [False, True])
def test_byte_limited_groups_resume_at_the_unread_position(tmp_path, monkeypatch, reaping):
    from contextlib import nullcontext

    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    assert wc.save_round(limit_ctx, "post_batch") is True
    expected = wc.read_working(tmp_path, "pause-task", 1)
    order = list(expand_order(json.loads(_file(tmp_path).read_bytes())["state"]))
    batch, reads = obs.container_parts, []

    def small_window(root, task_id, digests):
        found, covered = batch(root, task_id, digests, limit=1)
        reads.append((list(digests), covered))
        return found, covered

    monkeypatch.setattr(obs, "container_parts", small_window)
    monkeypatch.setattr(packs, "blob_bytes", lambda *_a, **_k: pytest.fail("unexpected per-part fallback"))
    with wc.defer_packed_parts() if reaping else nullcontext():
        assert wc.read_working(tmp_path, "pause-task", 1) == expected
    assert sum(covered < len(digests) for digests, covered in reads) >= 2
    assert [d for digests, covered in reads for d in digests[:covered]] == order


@pytest.mark.parametrize("sqlite_refusal", [False, True])
def test_under_an_admission_every_part_is_read_alone_and_a_refusal_stands(tmp_path, monkeypatch, sqlite_refusal):
    """Each part demands its own admission; refusing the real container never opens the alternate loose copy."""
    import sqlite3

    from ouroboros import task_source_store as tss

    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    assert wc.save_round(limit_ctx, "post_batch") is True
    first = next(expand_order(json.loads(_file(tmp_path).read_bytes())["state"]))
    _loose_part(tmp_path, first, keep_row=True)
    monkeypatch.setattr(obs, "container_parts", lambda *_a, **_k: pytest.fail("a group read under an admission"))
    refused, checked = tss.call_container_path(tmp_path, "pause-task"), []
    error = sqlite3.OperationalError("database is locked") if sqlite_refusal else BlockingIOError("may not open")

    def admit(path):
        checked.append(pathlib.Path(path))
        if pathlib.Path(path) == refused:
            raise error

    token = wc._ARCHIVE_ADMISSION.set(admit)
    try:
        with pytest.raises(type(error)) as raised:
            wc.read_working(tmp_path, "pause-task", 1)
        assert raised.value is error
        assert checked == [refused]
    finally:
        wc._ARCHIVE_ADMISSION.reset(token)


def test_a_boot_freezes_a_saved_attempt_opening_its_call_container_once_per_group(tmp_path, monkeypatch):
    """#4507 on the real path: a stop that keeps saved work, then the next boot (``restore_pending_from_snapshot``),
    freezes the exact state with one call-container open per 256 positions across stop and boot."""
    from ouroboros import task_source_store as tss
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._worker_recovery_helpers import _pool_events
    from tests.test_restart_saved_work import _stop_and_boot

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    write_task_result(tmp_path, "saved-root", "running", chat_id=0, root_task_id="saved-root")
    _ctx, limit = _state_fixture(tmp_path, task_id="saved-root", rounds=60)
    assert wc.save_round(limit, "pre_effect") is True
    workers.RUNNING["saved-root"] = {"task": {"id": "saved-root", "type": "task", "chat_id": 0, "_attempt": 1,
                                              "root_task_id": "saved-root"}, "worker_id": 0, "attempt": 1}
    order = list(expand_order(json.loads(_file(tmp_path, "saved-root").read_bytes())["state"]))
    assert order
    container, connect, opened = tss.call_container_path(tmp_path, "saved-root"), tss._connect, []
    monkeypatch.setattr(tss, "_connect", lambda *a, **k: opened.append(pathlib.Path(a[0])) or connect(*a, **k))
    _stop_and_boot(queue, workers)
    [row] = workers.PENDING
    assert opened.count(container) == -(-len(order) // 256)
    consumer, _limit = _loop_ctx(tmp_path, "saved-root", attempt=2)
    assert wc.load_recovery(consumer, row["_working_recovery"])["messages"] == limit.messages


def test_a_pausing_seed_and_a_park_source_are_completed_from_the_expanded_state(tmp_path):
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.budget_pause import STATE_PAUSING

    ctx, limit_ctx = _state_fixture(tmp_path, rounds=3)
    write_task_result(tmp_path, "pause-task", "running")
    assert wc.save_round(limit_ctx, "post_batch") is True
    from ouroboros.budget_pause import set_budget_pause

    row = {"pause_id": "p1", "state": STATE_PAUSING, "reason": "budget", "rail": "global_exhausted",
           "pause_generation": 1, "scope": "global", "task_attempt": 1, "source_ref": None}
    set_budget_pause(tmp_path, "pause-task", row)
    completed = wc.complete_pause_from_working(tmp_path, "pause-task", row, 1)
    source = json.loads(read_actor_source_bytes(tmp_path, "pause-task", completed["source_ref"]))
    assert source["messages"] == limit_ctx.messages and "$shared" not in json.dumps(source)


def test_a_pause_completion_issues_its_stops_before_reading_the_archive(tmp_path, monkeypatch):
    """#3814: the pause's own stop policy is observed before its working state is read, so an archive that cannot
    answer yet delays no stop. The caller's carrier (``stops``) keeps that observation; the completion that follows
    passes it as ``prior`` (a stop already issued is only re-read) and lands at the caller's clock."""
    from ouroboros import budget_pause as bp

    _ctx, limit_ctx = _state_fixture(tmp_path, rounds=2)
    write_task_result(tmp_path, "pause-task", "running")
    assert wc.save_round(limit_ctx, "post_batch") is True
    row = {"pause_id": "p1", "state": bp.STATE_PAUSING, "reason": "budget", "rail": "global_exhausted",
           "pause_generation": 1, "scope": "global", "task_attempt": 1, "source_ref": None}
    bp.set_budget_pause(tmp_path, "pause-task", row)
    order, observe = [], bp.observe_task_runs

    def observed(root, task_id, **kwargs):
        order.append(("observe", kwargs.get("stop_policy"), kwargs.get("prior")))
        return observe(root, task_id, **kwargs)

    def unanswered(*_args, **_kwargs):
        order.append(("read",))
        raise packs.EvidenceUnavailable("evidence_unavailable: the index cannot answer now", reason="busy")

    monkeypatch.setattr(bp, "observe_task_runs", observed)
    stops: dict = {}
    with monkeypatch.context() as busy:
        busy.setattr(wc, "_recovery_bytes", unanswered)
        with pytest.raises(packs.EvidenceUnavailable):
            wc.complete_pause_from_working(tmp_path, "pause-task", row, 1, stops=stops)
    issued = stops["external_runs"]
    assert order == [("observe", bp.STOP_POLICY_ALL, None), ("read",)]
    assert not bp.budget_pause_row(tmp_path, "pause-task").get("source_ref")
    completed = wc.complete_pause_from_working(tmp_path, "pause-task", row, 1, paused_at=1234.5, stops=stops)
    assert order[2:] == [("observe", bp.STOP_POLICY_ALL, issued)]
    assert completed["source_ref"] and completed["paused_at"] == 1234.5
    assert completed["external_runs"] == stops["external_runs"]


def test_the_packer_retires_the_parts_of_a_settled_task_and_keeps_a_live_tasks(tmp_path, monkeypatch):
    from ouroboros import store

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    ctx, limit_ctx = _state_fixture(tmp_path, task_id="settled", rounds=4)
    assert wc.save_round(limit_ctx, "post_batch") is True
    ctx2, limit2 = _state_fixture(tmp_path, task_id="live", rounds=3)
    assert wc.save_round(limit2, "post_batch") is True
    from ouroboros.utils import utc_now_iso

    legacy.as_an_earlier_body_wrote_it(tmp_path)  # the bodies an earlier body packed
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "settled", "status": "completed", "_schema_version": 1, "updated_at": utc_now_iso()})
        txn.store_task({"task_id": "live", "status": "running", "_schema_version": 1, "updated_at": utc_now_iso()})
    settled_parts = {p["sha256"] for p in _manifest(tmp_path, "settled")["shared_parts"]}
    live_parts = {p["sha256"] for p in _manifest(tmp_path, "live")["shared_parts"]}
    assert legacy.pack_settled(tmp_path)["packed"] == 1
    (_path, sidecar), = packs.list_sidecars(tmp_path, names=set(packs._task_sidecar_names(tmp_path, "settled")))
    members = {m["sha256"] for m in sidecar["members"]}
    assert settled_parts <= members
    assert settled_parts - live_parts, "the extra round must be read from the pack"
    for digest in settled_parts - live_parts:
        assert not (tmp_path / "observability" / "blobs" / f"{digest}.json.gz").exists()
    assert wc.read_working(tmp_path, "live", 1)[1]["messages"] == limit2.messages, "the live checkpoint reads: loose or packed parts"
    assert wc.read_working(tmp_path, "settled", 1)[1]["messages"] == limit_ctx.messages
    with wc.defer_packed_parts(), pytest.raises(BlockingIOError, match="awaits archive recovery"):
        wc.read_working(tmp_path, "settled", 1)


def _fold_workload(root, monkeypatch, *, large=False):
    """Three genuine replacements; retain the read and review in generation one only."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.context_compaction import _capsule_metadata, context_units
    from ouroboros.review_history_view import _body_message, body_binding
    from tests.test_context_view_tool import _facts, _fold, _long_read, _start

    ctx, limit = _loop_ctx(root, "view-task")
    size = 1_240_000 if large else 20_000
    common = {"role": "system", "content": "Synthetic preserved text (Ω). " * (size // 30)}
    review = "Synthetic reviewer: keep the earliest source.\n" * 240
    answers = {"answer": review, **({f"note_{i}": f"Synthetic attributed note {i}" for i in range(60)} if large else {})}
    wave = json.dumps(answers, ensure_ascii=False).encode()
    review_ref = store_actor_source_bytes(root, ctx.task_id, category="context_checkpoints",
                                         source_id="early-review", data=wave, extension="json")
    binding = body_binding(review_ref, "answer", review)
    original = [common, *_start()[1:], *_long_read("first-read"),
                *(_body_message({"binding": body_binding(review_ref, field, answer), "value": answer}, ctx.task_id)
                  for field, answer in answers.items())]
    view, previous = original, None
    for generation in range(1, 4):
        options = {"keep_unit_ids": []}
        if previous is not None:
            options["replace_note_ids"] = [next(u.unit_id for u in context_units(view) if u.generation)]
            view = [*view, _facts(f"round {2 * generation - 1}"), *_long_read(f"read-{generation}")]
        view = _fold(root, monkeypatch, ctx, view, f"fold-{generation}", root=root, **options)
        capsule, = (row for row in view if _capsule_metadata(row)[1])
        previous = _capsule_metadata(capsule)[1]
        assert previous["generation"] == generation and binding in previous["source_refs"]
        yield ctx, limit, view, previous, original, binding, wave


def test_three_folds_still_name_and_restore_the_earliest_packed_source(tmp_path, monkeypatch):
    from ouroboros import store
    from ouroboros.artifacts import read_actor_source_bytes, task_artifact_dir_path
    from ouroboros.context_compaction import _capsule_metadata, context_units
    from ouroboros.loop_round_limits import _run_round_compaction
    from ouroboros.review_history_view import load_review_history_view, retain_review_history_view
    from ouroboros.tools.compact_context import _compact_context, record_context_view
    from ouroboros.utils import utc_now_iso
    from tests._working_notes import _lineage
    from tests.test_context_view_tool import _context

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    refs = []
    for generation, (ctx, limit, view, meta, original, binding, wave) in enumerate(
            _fold_workload(tmp_path, monkeypatch), 1):
        refs.append(meta["checkpoint_ref"])
        record_context_view(ctx, view, [])
        _compact_context(ctx, inspect=True)
        limit.messages = [*view, {"role": "user", "content": f"Fresh note {generation}"}]
        record_context_view(ctx, limit.messages, [])
        limit.round_idx += 1
        wc.save_ready(limit)

    _raw, saved = wc.read_working(tmp_path, ctx.task_id, 1)
    capsule, = (row for row in saved["messages"] if _capsule_metadata(row)[1])
    newest = _capsule_metadata(capsule)[1]
    # A note names only its own fold (#5320): its checkpoint and the exact review binding, no earlier checkpoint.
    assert refs[-1] in newest["source_refs"] and binding in newest["source_refs"]
    assert not any(ref in newest["source_refs"] for ref in refs[:-1])
    assert saved["context_observations"]["_inspected_context_view"]["messages"] == view
    assert saved["context_observations"]["_last_context_observation"]["messages"] == limit.messages
    selected = retain_review_history_view(tmp_path, ctx.task_id, capsule=capsule, covered=[binding],
                                          applied_receipt=ctx._context_view_receipt)
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": ctx.task_id, "status": "completed", "_schema_version": 1,
                        "updated_at": utc_now_iso()})
    assert legacy.pack_settled(tmp_path)["packed"] == 1
    packed = task_artifact_dir_path(tmp_path, ctx.task_id, create=False)

    def reader(ref):
        return read_actor_source_bytes(tmp_path, ctx.task_id, ref, retained=False)

    for ref in (*refs, binding["source_ref"], selected["source_ref"]):
        assert not (packed / ref["path"]).exists(), ref
        assert hashlib.sha256(reader(ref)).hexdigest() == ref["sha256"]
    reviewed, = load_review_history_view(selected, reader)["covered"]
    assert reviewed == binding and reader(reviewed["source_ref"]) == wave
    unit = next(u for u in context_units(original, scope="dialogue") if "first-read" in u.source_text)
    notes = _lineage(newest, reader)  # through the packed checkpoints, newest first
    assert [note["checkpoint_ref"] for note in notes] == refs[::-1]
    address = next(ref for ref in notes[-1]["source_refs"] if ref.get("unit_id") == unit.unit_id)
    assert address == {"checkpoint_ref": refs[0], "unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}
    assert wc.read_working(tmp_path, ctx.task_id, 1)[0] == _raw
    for later in refs[1:]:
        assert not any(u.raw_sha256 == unit.raw_sha256 for u in context_units(json.loads(reader(later))["messages"]))
    record_context_view(ctx, saved["messages"], [])
    assert "requested" in _compact_context(ctx, restore_unit_refs=[address])
    restored = _run_round_compaction(copy.deepcopy(saved["messages"]), _context(tmp_path, ctx, [], monkeypatch))
    assert ctx._context_view_receipt["status"] == "applied"
    assert any("first-read" in str(row["content"]) for row in restored if row not in saved["messages"])


def test_reuse_does_not_replace_sorted_identity_with_ordered_identity(tmp_path, monkeypatch):
    ctx, limit = _loop_ctx(tmp_path)
    public = {"role": "system", "content": "é" * 5000, "meta": {"2": "two", "10": "ten"}}
    numbers = {**public, "meta": {2: "two", 10: "ten"}}
    secret = copy.deepcopy(public)
    suffix = f" api_key={SECRET}"
    secret["content"] = public["content"][:-len(suffix)] + suffix
    assert json.dumps(public) == json.dumps(numbers) and _json_bytes(public) != _json_bytes(numbers)
    limit.messages = [public]
    ctx._last_context_observation = {"messages": [copy.deepcopy(public)]}
    ctx._inspected_context_view = {"messages": [copy.deepcopy(public)]}
    encoded = []

    def sorted_bytes(item):
        if item in (public, numbers):
            encoded.append(item)
        return _json_bytes(item)

    monkeypatch.setattr(obs, "_json_bytes", sorted_bytes)
    assert wc.save_round(limit, "post_batch") and encoded == [public]
    assert wc.save_round(limit, "pre_effect") and encoded == [public]
    limit.messages += [numbers, secret]
    assert wc.save_round(limit, "pre_effect") and encoded == [public, numbers]
    hashes = token_digests(_file(tmp_path).read_bytes())
    assert hashlib.sha256(_json_bytes(numbers)).hexdigest() in hashes
    assert hashlib.sha256(_json_bytes(public)).hexdigest() in hashes
    assert SECRET.encode() in _file(tmp_path).read_bytes()
    assert all(SECRET.encode() not in packs.blob_bytes(tmp_path, part) for part in _manifest(tmp_path)["shared_parts"])
    assert wc.read_working(tmp_path, ctx.task_id, 1)[1]["messages"] == json.loads(json.dumps(limit.messages))


def test_reused_parts_never_ack_new_owner_words_before_replace(tmp_path, monkeypatch):
    import queue

    from ouroboros import utils
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message

    ctx, limit = _state_fixture(tmp_path, rounds=3)
    write_task_result(tmp_path, ctx.task_id, "running")
    assert wc.save_round(limit, "post_batch")
    prior_raw, prior = wc.read_working(tmp_path, ctx.task_id, 1)
    assert write_owner_message(tmp_path, "Fresh saved owner words", ctx.task_id, msg_id="fold-mail")
    _drain_incoming_messages(limit.messages, queue.Queue(), tmp_path, ctx.task_id, None,
                             limit.owner_msg_seen, owner_ctx=ctx, defer_content_ack=True)
    limit.round_idx += 1
    original = utils.write_bytes_atomic

    def fail_rolling(path, data, **kwargs):
        if path == _file(tmp_path, ctx.task_id):
            raise OSError("Synthetic checkpoint replace failure")
        return original(path, data, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(utils, "write_bytes_atomic", fail_rolling)
        wc.save_ready(limit)
    assert [row["msg_id"] for row in drain_owner_entries(tmp_path, ctx.task_id, set(), 1)] == ["fold-mail"]
    assert wc.read_working(tmp_path, ctx.task_id, 1)[0] == prior_raw
    wc.save_ready(limit)
    _, new = wc.read_working(tmp_path, ctx.task_id, 1)
    assert new["working"]["boundary"] == "ready" and new["round_idx"] == prior["round_idx"] + 1
    assert "fold-mail" in new["seen"] and not drain_owner_entries(tmp_path, ctx.task_id, set(), 1)
    assert any("Fresh saved owner words" in str(row.get("content")) for row in new["messages"])


@pytest.mark.parametrize("fault", [PermissionError, UnicodeDecodeError])
def test_manifest_read_failure_does_not_seed_an_empty_union(tmp_path, monkeypatch, fault):
    _, initial = _state_fixture(tmp_path, rounds=4)
    assert wc.save_round(initial, "post_batch")
    prior = _manifest(tmp_path)
    original = _file(tmp_path).read_bytes()
    manifest_path = obs.call_manifest_path(tmp_path, "pause-task", prior["call_id"])
    read = pathlib.Path.read_text
    ctx, retry = _state_fixture(tmp_path, rounds=4)
    retry.messages = [retry.messages[0]] + _transcript(1, start=50)[2:]
    ctx._last_context_observation = {"messages": copy.deepcopy(retry.messages), "tool_schemas": []}

    def temporarily_unreadable(path, *a, **kw):
        if path == manifest_path:
            if fault is UnicodeDecodeError:
                raise fault("utf-8", b"\xff", 0, 1, "synthetic read fault")
            raise fault("synthetic read fault")
        return read(path, *a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "read_text", temporarily_unreadable)
        with pytest.raises(fault):
            wc.save_round(retry, "ready")
    assert _file(tmp_path).read_bytes() == original
    assert _manifest(tmp_path) == prior
    assert wc.save_round(retry, "ready")
    manifest = _manifest(tmp_path)
    assert manifest["created_at"] == prior["created_at"]
    assert {ref["sha256"] for ref in prior["shared_parts"]} < {ref["sha256"] for ref in manifest["shared_parts"]}
