"""Request views stored once: skeleton placement plus parts, exact wholes, public parts, packer reach."""
from __future__ import annotations

import copy
import errno
import gzip
import hashlib
import json
import pathlib
import shutil
import stat

import pytest

from ouroboros import evidence_packs as packs
from ouroboros import observability as obs
from ouroboros.observability import _json_bytes
from ouroboros.shared_values import SharedValueMissing, token_digests, tokenize
from tests import _legacy_packs as legacy
from tests._source_store_helpers import delete_source

TOOLS = [{"type": "function", "function": {"name": f"tool_{i}", "description": "Ω " * 40 + str(i),
                                             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
         for i in range(20)]


def _transcript(rounds: int = 20, start: int = 0) -> list:
    messages = [{"role": "system", "content": "SYSTEM Ω " * 2000}, {"role": "user", "content": "Inspect the project."}]
    for index in range(start, start + rounds):
        call = f"call_{index}"
        messages += [
            {"role": "assistant", "content": f"Round {index}", "tool_calls": [
                {"id": call, "type": "function", "function": {"name": "tool_1", "arguments": json.dumps({"path": f"m{index}.py"})}}]},
            {"role": "tool", "tool_call_id": call, "content": f"File {index}: café / состояние / 😀\n" + "x" * 1500},
        ]
    return messages


def _view(messages, tools=TOOLS, **extra) -> dict:
    return {"messages": messages, "send_messages": messages, "tools": tools, "model": "m", "reasoning_effort": "high", **extra}


def _files(root: pathlib.Path) -> dict:
    base = root / "observability"
    return {p: p.stat().st_size for p in base.rglob("*") if p.is_file() and not p.name.startswith(".")}


def _persist(root, call_id, payload, call_type="llm_request", task_id="task", **kw):
    before = _files(root)
    refs = obs.persist_call(root, task_id=task_id, call_id=call_id, call_type=call_type, payload=payload, **kw)
    after = _files(root)
    manifest = json.loads(pathlib.Path(refs["manifest_ref"]["path"]).read_text(encoding="utf-8"))
    written = sum(size - before.get(path, 0) for path, size in after.items())  # new files and a container's growth
    return refs, manifest, written


def _row(root, ref, *, shared):
    """The stored bytes of a task's body (a view's skeleton with ``shared``) in its private call container."""
    from ouroboros import task_source_store as tss

    name, task = obs.call_body_name(ref["sha256"], ref["kind"], shared=shared), ref["task_id"]
    return tss.get_source_bytes(root, task, name, container_path=tss.call_container_path(root, task))


def _replace_row(root, task_id, name, data):
    from ouroboros import task_source_store as tss

    delete_source(root, task_id, name, container_path=tss.call_container_path(root, task_id))
    if data is not None:
        obs._store_bodies(root, task_id, {name: data})


def _skeleton(root, ref) -> bytes:
    """A view's skeleton: the task's call container row, else (a taskless or refused write) its loose placement."""
    held = _row(root, ref, shared=True) if ref.get("task_id") else None
    return held if held is not None else packs.read_loose_gzip(packs.shared_placement_path(root, ref["sha256"]))


def _task_row(root, task_id, status="completed"):
    from ouroboros import store
    from ouroboros.utils import utc_now_iso

    with store.open_store(root, write=True) as txn:
        txn.store_task({"task_id": task_id, "status": status, "_schema_version": 1, "updated_at": utc_now_iso()})


@pytest.fixture
def root(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    packs._READERS.clear()
    obs._TASK_PARTS.clear()
    yield data
    packs._READERS.clear()
    obs._TASK_PARTS.clear()


def test_a_request_view_stores_each_element_once_and_keeps_the_whole_digest(root):
    first = _view(_transcript())
    refs, manifest, written_first = _persist(root, "llm_1_request", first)
    ref = manifest["full_payload_ref"]
    redacted = obs.redact_projection(first).value
    assert ref["sha256"] == hashlib.sha256(_json_bytes(redacted)).hexdigest() and ref["size"] == len(_json_bytes(redacted))
    assert not pathlib.Path(ref["path"]).exists() and _row(root, ref, shared=True) is not None
    assert _row(root, ref, shared=False) is None, "the view is stored as its skeleton, not as a whole"
    assert ref["path"].endswith(f"{ref['sha256']}.json.gz"), "the ref names the canonical loose address"
    elements = {hashlib.sha256(_json_bytes(e)).hexdigest() for e in first["messages"] + first["tools"]}
    assert {part["sha256"] for part in manifest["shared_parts"]} == elements
    assert set(token_digests(_skeleton(root, ref))) == elements
    assert all(set(part) == {"sha256", "kind", "encoding", "size", "task_id"} for part in manifest["shared_parts"])
    for part in manifest["shared_parts"]:
        assert hashlib.sha256(packs.blob_bytes(root, part)).hexdigest() == part["sha256"]
    _manifest, payload, _ = obs.read_call_payload(root, task_id="task", call_id="llm_1_request")
    assert payload == json.loads(_json_bytes(redacted))
    assert obs.read_blob_ref(root, ref, raw_bytes=True) == _json_bytes(redacted)

    # The next call: an edit near the beginning (compaction replaced message 2) and three new messages.
    second = _view(copy.deepcopy(first["messages"]))
    second["messages"][2] = {"role": "assistant", "content": "[compacted] rounds 0-3 folded"}
    second["messages"] += _transcript(2, start=100)[2:5]
    _refs2, manifest2, written_second = _persist(root, "llm_2_request", second)
    ref2 = manifest2["full_payload_ref"]
    assert ref2["sha256"] == hashlib.sha256(_json_bytes(obs.redact_projection(second).value)).hexdigest()
    new_elements = {hashlib.sha256(_json_bytes(e)).hexdigest() for e in second["messages"]} - elements
    assert {part["sha256"] for part in manifest2["shared_parts"]} == new_elements and len(new_elements) == 4
    assert written_second * 10 < ref2["size"], f"call 2 wrote {written_second} B for a {ref2['size']} B view"
    assert written_first < ref["size"] * 1.5, "the first call writes the elements once plus the skeleton"
    _, payload2, _ = obs.read_call_payload(root, task_id="task", call_id="llm_2_request")
    assert payload2 == json.loads(_json_bytes(obs.redact_projection(second).value))


def test_the_physical_candidate_and_the_claudexor_request_share_parts_and_reconstruct_exactly(root):
    from ouroboros.model_send_seal import _read_blob_bytes, _reconstruct_blob_bytes, persist_physical_candidate
    from ouroboros.request_wire_contract import physical_candidate_bytes

    messages = _transcript(5)
    candidate = {"model": "m", "messages": messages, "tools": TOOLS, "max_tokens": 10}
    raw = physical_candidate_bytes(candidate)
    persisted = persist_physical_candidate(root, task_id="task", attempt_id="attempt-1", candidate=candidate,
                                           candidate_facts={"candidate_raw_sha256": hashlib.sha256(raw).hexdigest(),
                                                            "candidate_raw_size_bytes": len(raw),
                                                            "candidate_measurement_kind": "canonical_json_v1"})
    manifest = json.loads(pathlib.Path(persisted["manifest_ref"]["path"]).read_text())
    stored, intact = _read_blob_bytes(manifest)
    assert intact and stored == _reconstruct_blob_bytes(candidate), "the seal's reconstruction equals the spliced whole"
    assert manifest["model_send_seal"]["attempt_id"] == "attempt-1" and manifest["shared_parts"]
    physical_parts = {p["sha256"] for p in manifest["shared_parts"]}

    request = {"account": {"profileId": "p"}, "messages": messages, "tools": TOOLS, "options": {"effort": "high"}}
    refs, request_manifest, _ = _persist(root, "inv_model_request", request, call_type="llm_claudexor_request", keep_raw=True)
    assert request_manifest["full_payload_redacted"] is False
    assert request_manifest["full_payload_ref"]["sha256"] == hashlib.sha256(_json_bytes(request)).hexdigest()
    assert request_manifest["redacted_projection_ref"]["sha256"] == hashlib.sha256(_json_bytes(obs.redact_projection(request).value)).hexdigest()
    assert "shared_parts" not in request_manifest, "every element was listed by the candidate's manifest already"
    assert set(token_digests(_skeleton(root, request_manifest["full_payload_ref"]))) <= physical_parts
    assert obs.read_blob_ref(root, request_manifest["full_payload_ref"]) == json.loads(_json_bytes(request))
    assert obs.read_blob_ref(root, request_manifest["redacted_projection_ref"]) == json.loads(_json_bytes(request))


def test_the_public_skeleton_names_only_public_parts(root):
    secret = "ghp_" + "abcdefghijklmnopqrstuvwxyz123456"
    messages = _transcript(3) + [{"role": "tool", "tool_call_id": "x", "content": f"token: {secret}", "api_key": secret}]
    payload = _view(messages)
    _refs, manifest, _ = _persist(root, "inv_model_request", payload, call_type="llm_claudexor_request", keep_raw=True)
    private = set(token_digests(_skeleton(root, manifest["full_payload_ref"])))
    public = set(token_digests(_skeleton(root, manifest["redacted_projection_ref"])))
    redacted_elements = {hashlib.sha256(_json_bytes(e)).hexdigest()
                         for e in obs.redact_projection(payload).value["messages"] + TOOLS}
    assert public <= redacted_elements, "a public skeleton names only parts whose bytes are redacted"
    private_only = private - public
    assert len(private_only) == 1 and len(public - private) == 1, "the secret-bearing element: one private, one public part"
    for digest in private_only:
        assert secret.encode() in packs.blob_bytes(root, {"sha256": digest, "kind": "json", "encoding": "gzip"},
                                                   task_id="task")
    for digest in public:
        assert secret.encode() not in packs.blob_bytes(root, {"sha256": digest, "kind": "json", "encoding": "gzip"},
                                                       task_id="task")
    assert {p["sha256"] for p in manifest["shared_parts"]} == private | public
    assert manifest["redaction"]["redacted"] is True
    assert secret not in json.dumps(obs.read_blob_ref(root, manifest["redacted_projection_ref"]))


def test_other_records_and_views_without_elements_are_written_whole(root):
    for call_type, payload in (("tool_call", {"tool": "run", "messages": [{"role": "user", "content": "x"}]}),
                               ("llm_request", {"messages": [], "tools": []}),
                               ("llm_response", {"message": {"role": "assistant", "content": "ok", "tool_calls": [{"id": "c"}]}})):
        _refs, manifest, _ = _persist(root, f"{call_type}_1", payload, call_type=call_type)
        ref = manifest["full_payload_ref"]
        assert _row(root, ref, shared=False) is not None and _row(root, ref, shared=True) is None
        assert "shared_parts" not in manifest
        assert obs.read_blob_ref(root, ref) == json.loads(_json_bytes(obs.redact_projection(payload).value))


@pytest.mark.parametrize("keep_raw", [False, True])
def test_container_writes_and_hits_do_not_touch_legacy_blobs(root, monkeypatch, keep_raw):
    # A preexisting whole at the exact public digest must not divert a real task's write.
    payload = _view(_transcript(1), api_key="private-test-value")
    redacted = obs.redact_projection(payload).value
    legacy_sha = obs.write_blob(root, redacted)["sha256"]
    blobs = {base / "observability" / "blobs" for base in (root, root.resolve())}
    accesses = []

    def watch(method):
        def watched(path, *args, **kwargs):
            if isinstance(path, (str, pathlib.Path)):
                item = pathlib.Path(path)
                if any(item == base or base in item.parents for base in blobs):
                    accesses.append((method.__name__, item))
            return method(path, *args, **kwargs)
        return watched

    with monkeypatch.context() as spies:
        for name in ("exists", "is_file", "stat", "lstat", "resolve", "open", "mkdir"):
            spies.setattr(pathlib.Path, name, watch(getattr(pathlib.Path, name)))
        spies.setattr(gzip, "open", watch(gzip.open))
        for call_type in ("llm_request", "physical_llm_candidate", "llm_claudexor_request",
                          "llm_response", "llm_claudexor_response", "tool_dispatch"):
            record = obs.persist_call(root, task_id="task", call_id=call_type, call_type=call_type,
                                      payload=payload, keep_raw=keep_raw)
            manifest = json.loads(pathlib.Path(record["manifest_ref"]["path"]).read_bytes())
            for ref in (manifest["full_payload_ref"], record["redacted_projection_ref"]):
                assert ref["compressed_size"] == 0 and ref["task_id"] == "task"
                assert obs.read_blob_ref(root, ref, raw_bytes=True) == obs.container_blob_bytes(root, ref)
            if call_type == "llm_request":
                assert record["redacted_projection_ref"]["sha256"] == legacy_sha
                assert manifest["shared_parts"]  # the writer really split the view despite the existing whole
        for ref in (obs.write_blob(root, payload, task_id="task"),
                    obs.write_blob_bytes(root, _json_bytes(payload), task_id="task"),
                    obs.write_shared_blob(root, payload, {}, task_id="task")):
            assert ref["compressed_size"] == 0 and obs.read_blob_ref(root, ref, raw_bytes=True) == _json_bytes(payload)
    assert accesses == []


@pytest.mark.parametrize("task_id", ["task", "llm"], ids=["enospc", "taskless"])
def test_a_verified_loose_whole_needs_no_publication(root, monkeypatch, task_id):
    from ouroboros import task_source_store as tss
    from ouroboros.context_timing import measured_sections, section_spans

    payload = _view(_transcript(2))
    legacy = obs.write_blob(root, obs.redact_projection(payload).value)  # an older body's whole view
    loose = pathlib.Path(legacy["path"])
    original = loose.read_bytes()
    mkdir, attempts = pathlib.Path.mkdir, []

    def refuse_container(*args, **kwargs):
        attempts.append(args[1])
        raise OSError(errno.ENOSPC, "the call container is full")

    def refuse_blob_directory(path, *args, **kwargs):
        assert path != loose.parent, "the existing loose whole does not need directory preparation"
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(tss, "put_sources", refuse_container)
    monkeypatch.setattr(pathlib.Path, "mkdir", refuse_blob_directory)
    monkeypatch.setattr(obs, "_publish_blob_file", lambda *_a, **_kw: pytest.fail("would try to write a loose blob"))
    with measured_sections():
        result = obs.persist_call(root, task_id=task_id, call_id="old-view", call_type="llm_request", payload=payload)
        parts = {}
        shared_ref = obs.write_shared_blob(root, obs.redact_projection(payload).value, parts)
        assert not section_spans()["work"].get("new_parts") and parts == {}
    admitted = []
    manifest = json.loads(pathlib.Path(result["manifest_ref"]["path"]).read_bytes())
    ref = manifest["full_payload_ref"]
    assert attempts == ([task_id] if task_id == "task" else [])
    assert "shared_parts" not in manifest and ref["path"] == legacy["path"] == shared_ref["path"]
    assert ref["compressed_size"] == shared_ref["compressed_size"] == len(original)
    assert obs.read_blob_ref(root, ref, raw_bytes=True, admit=admitted.append) == _json_bytes(obs.redact_projection(payload).value)
    assert admitted == [loose] and loose.read_bytes() == original and list(loose.parent.glob("*.gz")) == [loose]


@pytest.mark.skipif(not obs.posix_private_modes_supported(), reason="POSIX file modes")
@pytest.mark.parametrize("task_id", ["task", "llm"], ids=["enospc", "taskless"])
@pytest.mark.parametrize("stopped", [False, True], ids=["private", "stop"])
def test_reused_loose_whole_repairs_modes_only_while_open(root, monkeypatch, task_id, stopped):
    from ouroboros import task_source_store as tss
    from ouroboros.task_custody import PublicationClosed, publication_fence

    payload = {"messages": [{"role": "user", "content": "a private request"}]}
    raw = _json_bytes(payload)
    loose = root.resolve() / "observability" / "blobs" / f"{hashlib.sha256(raw).hexdigest()}.json.gz"
    loose.parent.mkdir(parents=True)
    loose.write_bytes(gzip.compress(raw))
    loose.parent.chmod(0o755)
    loose.chmod(0o644)
    original, identity = loose.read_bytes(), loose.stat()
    mkdir, held_gzip, attempts, verified = pathlib.Path.mkdir, obs._held_gzip, [], []

    def refuse_container(_drive, task, *_args, **_kwargs):
        attempts.append(task)
        raise OSError(errno.ENOSPC, "the call container is full")

    def refuse_blob_directory(path, *args, **kwargs):
        assert path != loose.parent, "the existing whole needs no mkdir"
        return mkdir(path, *args, **kwargs)

    def read_existing(path, size):
        found = held_gzip(path, size)
        assert path == loose and found == raw
        verified.append(path)  # close after the real read, before permission repair
        return found

    monkeypatch.setattr(tss, "put_sources", refuse_container)
    monkeypatch.setattr(pathlib.Path, "mkdir", refuse_blob_directory)
    monkeypatch.setattr(obs, "_held_gzip", read_existing)
    monkeypatch.setattr(obs, "_publish_blob_file", lambda *_a, **_kw: pytest.fail("would rewrite a loose blob"))
    parts = {}
    with publication_fence(lambda: stopped and bool(verified)):
        if stopped:
            with pytest.raises(PublicationClosed):
                obs.write_shared_blob(root, payload, parts, task_id=task_id)
        else:
            ref = obs.write_shared_blob(root, payload, parts, task_id=task_id)
            assert ref["path"] == str(loose) and ref["compressed_size"] == len(original)
    assert attempts == (["task"] if task_id == "task" else [])
    assert verified == [loose] and not parts and list(loose.parent.glob("*.gz")) == [loose]
    assert stat.S_IMODE(loose.parent.stat().st_mode) == (0o755 if stopped else 0o700)
    assert stat.S_IMODE(loose.stat().st_mode) == (0o644 if stopped else 0o600)
    assert (loose.stat().st_ino, loose.stat().st_mtime_ns) == (identity.st_ino, identity.st_mtime_ns)
    assert loose.read_bytes() == original


@pytest.mark.parametrize("task_id", ["task", ""], ids=["container", "loose"])
def test_write_shared_blob_leaves_declared_archive_parts_in_place(root, task_id):
    from ouroboros.context_timing import measured_sections, section_spans

    declared, fresh = {"content": "archived part"}, {"content": "new part"}
    packed = legacy.member(_json_bytes(declared))
    pack, sidecar = legacy.write_pack(root, "old", 1, [packed])
    legacy.index(root, pack, sidecar)
    digest, new_digest = packed["sha256"], hashlib.sha256(_json_bytes(fresh)).hexdigest()
    parts = {digest: packed}
    payload = {"messages": [declared, fresh]}
    with measured_sections():
        ref = obs.write_shared_blob(root, payload, parts, task_id=task_id)
        assert section_spans()["work"]["new_parts"] == len(_json_bytes(fresh))
    assert set(parts) == {digest, new_digest} and parts[digest] is packed
    assert not (root / "observability" / "blobs" / f"{digest}.json.gz").exists()
    if task_id:
        assert _row(root, {**parts[digest], "task_id": task_id}, shared=False) is None
    assert set(token_digests(_skeleton(root, ref))) == {digest, new_digest}
    assert obs.read_blob_ref(root, ref, raw_bytes=True) == _json_bytes(payload)


@pytest.mark.parametrize("failure", ["loose-publication", "ref-size"])
def test_write_shared_blob_does_not_change_the_inventory_on_failure(root, monkeypatch, failure):
    listed = {"content": "existing part"}
    raw = _json_bytes(listed)
    digest = hashlib.sha256(raw).hexdigest()
    parts = obs.write_parts(root, {digest: raw})
    original = parts[digest]
    payload = {"messages": [listed, {"content": "new part"}]}

    def fail(*_args, **_kwargs):
        assert parts == {digest: original}
        raise OSError(errno.EIO, "shared write interrupted")

    target = "_publish_blob_file" if failure == "loose-publication" else "_blob_ref"
    monkeypatch.setattr(obs, target, fail)
    with pytest.raises(OSError, match="shared write interrupted"):
        obs.write_shared_blob(root, payload, parts)
    assert parts == {digest: original} and parts[digest] is original


@pytest.mark.parametrize("bad_whole", ["wrong_sha", "too_large", "directory"])
def test_a_loose_name_alone_does_not_replace_a_view(root, monkeypatch, bad_whole):
    from ouroboros import task_source_store as tss

    payload = _view(_transcript(1))
    raw = _json_bytes(obs.redact_projection(payload).value)
    digest = hashlib.sha256(raw).hexdigest()
    whole = root / "observability" / "blobs" / f"{digest}.json.gz"
    whole.parent.mkdir(parents=True)
    if bad_whole == "directory":
        whole.mkdir()
    else:
        with gzip.open(whole, "wb") as stream:
            stream.write((b"!" + raw[1:]) if bad_whole == "wrong_sha" else raw + b"!")

    def refuse_container(*_a, **_kw):
        raise OSError(errno.ENOSPC, "the call container is full")

    monkeypatch.setattr(tss, "put_sources", refuse_container)
    _, manifest, _ = _persist(root, "new-view", payload)
    ref = manifest["full_payload_ref"]
    placement = packs.shared_placement_path(root, digest)
    assert ref["sha256"] == digest and ref["compressed_size"] == placement.stat().st_size
    assert set(token_digests(packs.read_loose_gzip(placement))) == {p["sha256"] for p in manifest["shared_parts"]}
    assert obs.read_blob_ref(root, ref, raw_bytes=True) == raw


@pytest.mark.parametrize("legacy_side", ["raw", "projection"])
def test_loose_fallback_prunes_only_parts_exclusive_to_the_reused_view(root, monkeypatch, legacy_side):
    from ouroboros import task_source_store as tss
    from ouroboros.context_timing import measured_sections, section_spans

    payload = _view([{"role": "user", "content": "same element"}, {"role": "tool", "api_key": "private-fixture"}], tools=[])
    exact = {"raw": payload, "projection": obs.redact_projection(payload).value}
    saved = obs.write_blob(root, exact[legacy_side])
    legacy_path = pathlib.Path(saved["path"])
    other_side = "projection" if legacy_side == "raw" else "raw"
    wanted = tokenize(exact[other_side], _json_bytes).parts
    own = tokenize(exact[legacy_side], _json_bytes).parts
    assert len(wanted.keys() & own.keys()) == len(own.keys() - wanted.keys()) == 1

    def refuse_container(*_a, **_kw):
        raise OSError(errno.ENOSPC, "the call container is full")

    monkeypatch.setattr(tss, "put_sources", refuse_container)
    with measured_sections():
        _, manifest, _ = _persist(root, "two-views", payload, keep_raw=True)
        assert section_spans()["work"].get("new_parts") == sum(map(len, wanted.values()))
    refs = {"raw": manifest["full_payload_ref"], "projection": manifest["redacted_projection_ref"]}
    assert manifest["full_payload_redacted"] is False
    for side, ref in refs.items():
        assert obs.read_blob_ref(root, ref, raw_bytes=True) == _json_bytes(exact[side])
    placement = packs.shared_placement_path(root, refs[other_side]["sha256"])
    assert refs[other_side]["compressed_size"] == placement.stat().st_size
    assert refs[legacy_side]["compressed_size"] == legacy_path.stat().st_size
    assert {part["sha256"] for part in manifest["shared_parts"]} == set(wanted)
    assert {path.name for path in legacy_path.parent.glob("*.gz")} == {
        legacy_path.name, placement.name, *(f"{digest}.json.gz" for digest in wanted)}


def test_the_reader_admits_every_physical_file_bounds_bytes_and_types_missing_and_damage(root):
    _refs, manifest, _ = _persist(root, "llm_1_request", _view(_transcript(2)))
    ref = manifest["full_payload_ref"]
    seen = []
    assert obs.read_blob_ref(root, ref, admit=seen.append) == json.loads(_json_bytes(obs.redact_projection(_view(_transcript(2))).value))
    assert [p.name for p in seen] == ["task.sqlite"]
    with pytest.raises(ValueError, match="byte limit"):
        obs.read_blob_ref(root, ref, max_bytes=ref["size"] - 1)
    with pytest.raises(ValueError, match="byte limit"):
        packs.blob_bytes(root, {**ref, "size": None}, max_bytes=ref["size"] - 1)
    denied = []

    def refuse(path):
        denied.append(path.name)
        raise PermissionError("not admitted")

    with pytest.raises(PermissionError):
        obs.read_blob_ref(root, ref, admit=refuse)
    assert denied == ["task.sqlite"]

    selected = []
    assert obs.container_blob_bytes(root, ref, _skeleton_out=selected)
    assert selected == [_skeleton(root, ref)]
    part = manifest["shared_parts"][0]
    part_name = obs.call_body_name(part["sha256"], "json")
    kept = _row(root, part, shared=False)
    _replace_row(root, "task", part_name, b'{"damaged": true}')
    with pytest.raises(packs.EvidenceCorrupt):
        obs.read_blob_ref(root, ref)
    _replace_row(root, "task", part_name, None)
    with pytest.raises(FileNotFoundError, match=part["sha256"]):
        obs.read_blob_ref(root, ref)
    _replace_row(root, "task", part_name, kept)
    assert obs.read_blob_ref(root, ref, raw_bytes=True)
    _replace_row(root, "task", obs.call_body_name(ref["sha256"], "json", shared=True), b'{"tampered": true}')
    with pytest.raises(packs.EvidenceCorrupt):
        obs.read_blob_ref(root, ref)
    rejected = []
    with pytest.raises(packs.EvidenceCorrupt):
        obs.container_blob_bytes(root, ref, _skeleton_out=rejected)
    assert rejected == []
    with pytest.raises(SharedValueMissing):
        from ouroboros.shared_values import splice
        splice(_json_bytes({"messages": [{"$shared": "f" * 64}]}), {})


def test_export_still_materializes_the_container_view_for_an_older_reader(root):
    from ouroboros import task_source_export as tse

    _task_row(root, "task", status="running")
    payload = _view(_transcript(1))
    _, manifest, _ = _persist(root, "export-view", payload)
    ref = manifest["full_payload_ref"]
    placement = packs.shared_placement_path(root, ref["sha256"])
    placement.parent.mkdir(parents=True)
    with gzip.open(placement, "wb") as stream:
        stream.write(b"incorrect placement")
    original = _row(root, ref, shared=True)
    assert not pathlib.Path(ref["path"]).exists() and ref["compressed_size"] == 0
    report = {}
    obs.export_call_bodies_for_older_body(root, tse.STEP_1, report)
    assert not report.get("skipped_containers") and report["call_bodies"] == len(manifest["shared_parts"]) + 1
    assert packs.read_loose_gzip(placement) == original == _row(root, ref, shared=True)
    loose_only = {key: value for key, value in ref.items() if key != "task_id"}
    assert obs.read_blob_ref(root, loose_only, raw_bytes=True) == _json_bytes(obs.redact_projection(payload).value)


def test_the_packer_keeps_the_whole_and_every_part_and_retires_the_placement(root):
    first, second = _view(_transcript(4)), _view(_transcript(6))
    _r1, manifest1, _ = _persist(root, "llm_1_request", first, task_id="settled")
    _r2, manifest2, _ = _persist(root, "llm_2_request", second, task_id="settled")
    legacy.as_an_earlier_body_wrote_it(root)  # the bodies an earlier body packed
    _task_row(root, "settled")
    wholes = {manifest1["full_payload_ref"]["sha256"], manifest2["full_payload_ref"]["sha256"]}
    parts = {p["sha256"] for m in (manifest1, manifest2) for p in m.get("shared_parts", [])}
    assert legacy.pack_settled(root)["packed"] == 1
    [(_pack, sidecar)] = packs.list_sidecars(root, names=set(packs._task_sidecar_names(root, "settled")))
    members = {m["sha256"] for m in sidecar["members"]}
    assert wholes <= members and parts <= members and len(members) == len(wholes | parts)
    assert not any(packs.shared_placement_path(root, sha).exists() for sha in wholes), "placements retired"
    assert not any((root / "observability" / "blobs" / f"{sha}.json.gz").exists() for sha in parts), "parts retired"
    for call_id, view in (("llm_1_request", first), ("llm_2_request", second)):
        _m, payload, _ = obs.read_call_payload(root, task_id="settled", call_id=call_id)
        assert payload == json.loads(_json_bytes(obs.redact_projection(view).value))
    # The standalone unpacker restores whole views an older body reads as plain loose blobs.
    import subprocess
    import sys

    result = subprocess.run([sys.executable, str(packs.packs_dir(root) / packs.UNPACKER_NAME), "settled"],
                            capture_output=True, text=True, cwd=str(packs.packs_dir(root)))
    assert result.returncode == 0, result.stdout + result.stderr
    for sha in wholes:
        loose = root / "observability" / "blobs" / f"{sha}.json.gz"
        assert hashlib.sha256(packs.read_loose_gzip(loose)).hexdigest() == sha


def test_a_part_shared_with_a_live_task_stays_loose_and_each_view_still_reads(root):
    shared_messages = _transcript(3)
    _r1, manifest_settled, _ = _persist(root, "llm_1_request", _view(shared_messages), task_id="settled")
    _r2, manifest_live, _ = _persist(root, "llm_1_request", _view(shared_messages + [{"role": "user", "content": "more"}]),
                                     task_id="live")
    legacy.as_an_earlier_body_wrote_it(root)  # the bodies an earlier body packed
    _task_row(root, "settled")
    _task_row(root, "live", status="running")
    shared_parts = {p["sha256"] for p in manifest_settled["shared_parts"]}
    live_parts = {p["sha256"] for p in manifest_live["shared_parts"]}
    assert shared_parts < live_parts, "each task lists every part it uses once: reachability is per task"
    assert legacy.pack_settled(root)["packed"] == 1
    settled_ref = manifest_settled["full_payload_ref"]
    assert not packs.shared_placement_path(root, settled_ref["sha256"]).exists(), "the settled view's placement retired"
    assert all((root / "observability" / "blobs" / f"{sha}.json.gz").is_file() for sha in shared_parts)
    assert packs.shared_placement_path(root, manifest_live["full_payload_ref"]["sha256"]).is_file()
    assert packs.blob_bytes(root, settled_ref) == _json_bytes(obs.redact_projection(_view(shared_messages)).value)
    live_whole = packs.blob_bytes(root, manifest_live["full_payload_ref"])
    assert hashlib.sha256(live_whole).hexdigest() == manifest_live["full_payload_ref"]["sha256"]
    # The sharer settles later: its own pass packs its whole and its parts (a shared sha is duplicated per pack).
    for sha in shared_parts:  # as if the settled task's parts had been retired first: the pack still serves them
        (root / "observability" / "blobs" / f"{sha}.json.gz").unlink()
    assert packs.blob_bytes(root, manifest_live["full_payload_ref"]) == live_whole, "parts come from the other task's pack"
    _task_row(root, "live")
    members = legacy.task_members(root, "live")  # every member's bytes at hand, loose or packed
    assert {m["sha256"] for m in members} == live_parts | {manifest_live["full_payload_ref"]["sha256"]}
    assert legacy.pack_settled(root)["packed"] == 1
    assert not packs.shared_placement_path(root, manifest_live["full_payload_ref"]["sha256"]).exists()
    assert packs.blob_bytes(root, manifest_live["full_payload_ref"]) == live_whole


@pytest.mark.parametrize("task", ["promoted", "promoted_"])
def test_a_child_root_promotion_leaves_a_readable_whole_in_the_parent(tmp_path, task):
    from ouroboros import headless

    parent = tmp_path / "canonical"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = _view(_transcript(2))
    obs.persist_call(child, task_id=task, call_id="llm_1_request", call_type="llm_request", payload=payload)
    _rewritten, state = obs.promote_child_task_refs(parent, child, task, {})
    assert state["status"] == "complete" and state["call_inventory_preserved"]
    shutil.rmtree(child)
    manifest, restored, _ = obs.read_call_payload(parent, task_id=task, call_id="llm_1_request")
    assert manifest["task_id"] == task and manifest["call_id"] == "llm_1_request"
    assert restored == json.loads(_json_bytes(obs.redact_projection(payload).value))
    ref = manifest["full_payload_ref"]
    assert ref["path"].endswith(f"{ref['sha256']}.json.gz") and not pathlib.Path(ref["path"]).exists()
    assert _row(parent, ref, shared=True) is not None and _row(parent, ref, shared=False) is None, \
        "the parent holds the skeleton, not a materialized whole"
    for part in manifest["shared_parts"]:  # every part came along
        assert hashlib.sha256(_row(parent, part, shared=False)).hexdigest() == part["sha256"]


def test_two_owners_in_one_calls_directory_promote_distinct_slots(tmp_path):
    from ouroboros import headless
    from tests._store_shared import remove_store_tree

    parent = tmp_path / "canonical"
    child = headless.prepare_task_drive(parent, "report", "empty")
    expected = {"report": ("llm_a_response", "first answer"), "report_": ("llm_b_response", "second answer")}
    for task, (call, text) in expected.items():
        obs.persist_call(child, task_id=task, call_id=call, call_type="llm_response",
                         payload={"message": {"content": text}})
    assert (obs.call_manifest_path(child, "report", "llm_a_response").parent ==
            obs.call_manifest_path(child, "report_", "llm_b_response").parent)
    for task, (call, text) in expected.items():
        # The first promotion must neither reject a proved sibling slot nor move it under the wrong owner.
        _, state = obs.promote_child_task_refs(parent, child, task, {})
        assert (state["status"], state["call_inventory_preserved"]) == ("complete", True), state
        assert obs.latest_llm_response_text(child, task) == text
        assert obs.read_call_payload(parent, task_id=task, call_id=call)[0]["task_id"] == task
        if task == "report":
            assert not obs.call_manifest_path(parent, "report_", "llm_b_response").exists()
    remove_store_tree(child)
    for task, (call, text) in expected.items():
        manifest, payload, _ = obs.read_call_payload(parent, task_id=task, call_id=call)
        assert (manifest["task_id"], manifest["call_id"], payload["message"]["content"]) == (task, call, text)
        assert obs.latest_llm_response_text(parent, task) == text


def test_a_child_whose_later_call_sorts_first_is_promoted_complete_in_one_pass(root, tmp_path):
    """A later call's view reuses parts only the first call's manifest listed (``persist_call`` lists a part once per
    process); the inventory walks manifests by call id, which sorts in no time order. Every manifest's parts still
    land before any skeleton verifies, so one pass promotes the child complete and its drive can go."""
    from ouroboros import headless

    parent, task = tmp_path / "canonical", "promoted"
    child = headless.prepare_task_drive(parent, task, "empty")
    first, later = _view(_transcript(2)), _view(_transcript(3))
    obs.persist_call(child, task_id=task, call_id="llm_z_request", call_type="llm_request", payload=first)
    obs.persist_call(child, task_id=task, call_id="llm_a_request", call_type="llm_request", payload=later)
    manifests = {call: json.loads(obs.call_manifest_path(child, task, call).read_text(encoding="utf-8"))
                 for call in ("llm_z_request", "llm_a_request")}
    listed = {call: {p["sha256"] for p in manifest.get("shared_parts") or []} for call, manifest in manifests.items()}
    skeleton = _skeleton(child, manifests["llm_a_request"]["full_payload_ref"])
    assert set(token_digests(skeleton)) & listed["llm_z_request"] - listed["llm_a_request"], \
        "the later view names parts only the earlier manifest lists"
    _rewritten, state = obs.promote_child_task_refs(parent, child, task, {})
    assert (state["status"], state["call_inventory_preserved"], state["pending_refs"]) == ("complete", True, [])
    shutil.rmtree(child)
    for call, payload in (("llm_z_request", first), ("llm_a_request", later)):
        _manifest, restored, _ = obs.read_call_payload(parent, task_id=task, call_id=call)
        assert restored == json.loads(_json_bytes(obs.redact_projection(payload).value)), call


def test_a_view_named_outside_a_manifest_brings_its_parts_and_the_child_can_go(tmp_path):
    """A request view that a trace or usage fact names directly, with no call manifest listing its parts, is
    promoted with them: the parent splices the exact whole and the child's drive holds nothing pending."""
    from ouroboros import headless

    parent, task = tmp_path / "canonical", "promoted"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = _view(_transcript(2))
    ref = obs.write_shared_blob(child, payload, {})
    assert packs.shared_placement_path(child, ref["sha256"]).is_file() and token_digests(_skeleton(child, ref))
    row = {"trace_refs": {"timeout_repeat": {"first": ref}}}  # the task result names the view itself
    promoted, state = obs.promote_child_task_refs(parent, child, task, row)
    assert state["status"] == "complete" and state["pending_refs"] == [], state
    assert promoted["trace_refs"]["timeout_repeat"]["first"]["path"].startswith(str(parent))
    shutil.rmtree(child)
    assert packs.blob_bytes(parent, {**ref, "path": ""}) == _json_bytes(payload)


@pytest.mark.parametrize("layout", ["sqlite", "gzip"])
@pytest.mark.parametrize("case", ["indexed", "index-row-withdrawn", "stop-after-proof"])
def test_tagged_trace_view_part_needs_fresh_child_index_proof_after_private_write_refusal(
        tmp_path, monkeypatch, case, layout):
    from ouroboros import headless, source_retention, store_access, task_custody, task_source_store as tss
    from tests._packed_read_probe import count_packed_reads, release_pack_readers
    from tests._store_shared import remove_store_tree

    parent, task = tmp_path / "canonical", "trace-part"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"messages": [{"role": "user", "content": "One undeclared archived part"}]}
    member = legacy.member(_json_bytes(payload["messages"][0]))
    digest, exact = member["sha256"], member["data"]
    pack, sidecar = legacy.write_pack(child, task, 1, [member])
    legacy.index(child, pack, sidecar)
    # The part lives only in the indexed child pack. The initial SQLite splice needs its index;
    # a tagged loose splice and the separate scoped carry can read the own sidecar first.
    ref = obs.write_shared_blob(child, payload, {digest: {}}, task_id=task)
    part_name = obs.call_body_name(digest, "json")
    view_name = obs.call_body_name(ref["sha256"], "json", shared=True)
    skeleton = _skeleton(child, ref)
    assert token_digests(skeleton) == [digest]
    child_view = packs.shared_placement_path(child, ref["sha256"])
    if layout == "gzip":
        child_view.parent.mkdir(parents=True, exist_ok=True)
        child_view.write_bytes(gzip.compress(skeleton))
        assert delete_source(child, task, view_name, container_path=tss.call_container_path(child, task))
        assert _row(child, ref, shared=True) is None
    else:
        assert not child_view.exists()
    assert _row(child, {**ref, "sha256": digest}, shared=False) is None
    assert not (child / "observability" / "blobs" / f"{part_name}.gz").exists()
    assert not obs.call_manifest_directory(child, task).exists()

    row = {"trace_refs": {"timeout_repeat": {"first": ref}}}
    dest = parent / "observability" / "blobs" / f"{part_name}.gz"
    parent_view = packs.shared_placement_path(parent, ref["sha256"])
    writes, lookups, proofs = [], [], []
    put, placements, taskless = tss.put_sources, packs._placements, source_retention.read_taskless_blob

    def refuse_part(root, owner, rows, **kwargs):
        for record in rows if root == parent else ():
            if record["path"] in {part_name, view_name}:
                writes.append((owner, record["path"]))
            if record["path"] == part_name:
                if case == "index-row-withdrawn":
                    with packs.open_index(child, write=True) as conn:
                        conn.execute("DELETE FROM members WHERE sha256 = ?", (digest,))
                raise OSError(errno.ENOSPC, "fixture: destination refused the private part")
        return put(root, owner, rows, **kwargs)

    def locate(root, **kwargs):
        if root == child and kwargs.get("sha256") == digest and kwargs.get("seek"):
            lookups.append((bool(writes), store_access.bounded_wait(30)))
        return placements(root, **kwargs)

    def prove(*args, **kwargs):
        result = taskless(*args, **kwargs)
        if result is not None and args[0] == child and args[2].get("sha256") == digest:
            proofs.append(result)
        return result

    with monkeypatch.context() as fault:
        fault.setattr(tss, "put_sources", refuse_part)
        fault.setattr(packs, "_placements", locate)
        fault.setattr(source_retention, "read_taskless_blob", prove)
        reads = count_packed_reads(fault)
        try:
            with task_custody.publication_fence(lambda: case == "stop-after-proof" and bool(proofs)):
                if case == "stop-after-proof":
                    with pytest.raises(task_custody.PublicationClosed):
                        obs.promote_child_task_refs(parent, child, task, row)
                else:
                    promoted, state = obs.promote_child_task_refs(parent, child, task, row)
            # Only SQLite needs the index on the initial splice. In both formats, proof after the
            # refusal selects it afresh and reuses the separately verified carry of the unchanged member.
            assert lookups == ([(False, 0)] if layout == "sqlite" else []) + [(True, 0)], lookups
            assert reads[(pack.name, 0)] == 2, reads
        finally:
            release_pack_readers(child)

    if case == "indexed":
        assert writes == [(task, part_name)] + ([(task, view_name)] if layout == "sqlite" else [])
        assert len(proofs) == 1 and proofs[0][0] == exact and proofs[0][1][3]
        assert state["status"] == "complete" and state["call_inventory_preserved"], state
        assert state["pending_refs"] == state["unavailable_refs"] == [], state
        retained = promoted["trace_refs"]["timeout_repeat"]["first"]
        assert (retained["task_id"], retained["sha256"]) == (task, ref["sha256"])
        assert pathlib.Path(retained["path"]).is_relative_to(parent)
        remove_store_tree(child)
        assert gzip.decompress(dest.read_bytes()) == exact
        assert obs.read_blob_ref(parent, {**retained, "path": ""}, raw_bytes=True) == _json_bytes(payload)
        if layout == "gzip":
            assert packs.read_loose_gzip(parent_view) == skeleton
            assert _row(parent, retained, shared=True) is None
        else:
            assert not parent_view.exists()
            assert obs.container_blob_bytes(parent, retained) == _json_bytes(payload)
        assert _row(parent, retained, shared=False) is None and not pathlib.Path(retained["path"]).exists()
    else:
        assert writes == [(task, part_name)] and not dest.exists() and child.exists()
        assert not parent_view.exists()
        assert _row(parent, ref, shared=True) is None
        if case == "index-row-withdrawn":
            assert not proofs and state["status"] == "incomplete" and not state["unavailable_refs"], state
            assert any(fact.get("sha256") == ref["sha256"] for fact in state["pending_refs"]), state
            assert promoted == row


def test_a_child_view_beside_a_packed_task_proves_each_shared_part_once_then_checks_each_new_whole(root, monkeypatch):
    """The parts a child's views share with an already packed task are each decoded once, by their own node: every
    NEW skeleton is then checked as the whole it splices to from the walk's bounded part cache (a token repeated in
    ``send_messages`` included), never decoding a part again only to learn the parent already holds it."""
    from ouroboros import headless
    from tests._packed_read_probe import count_packed_reads

    settled = _transcript(2)
    _persist(root, "llm_1_request", _view(settled), task_id="settled")
    legacy.as_an_earlier_body_wrote_it(root)  # the bodies an earlier body packed
    _task_row(root, "settled")
    assert legacy.pack_settled(root)["packed"] == 1  # the shared parts are pack members only now
    task = "promoted"
    child = headless.prepare_task_drive(root, task, "empty")
    views = [_view(settled[:2] + [{"role": "user", "content": f"Question {index}"}]) for index in range(3)]
    for index, view in enumerate(views):
        obs.persist_call(child, task_id=task, call_id=f"llm_{index}_request", call_type="llm_request", payload=view)
    reads = count_packed_reads(monkeypatch)
    _rewritten, state = obs.promote_child_task_refs(root, child, task, {})
    assert (state["status"], state["pending_refs"]) == ("complete", []), state
    assert reads and set(reads.values()) == {1}, reads
    shutil.rmtree(child)
    for index, view in enumerate(views):
        _manifest, restored, _ = obs.read_call_payload(root, task_id=task, call_id=f"llm_{index}_request")
        assert restored == json.loads(_json_bytes(obs.redact_projection(view).value))


def test_promotion_carries_the_healthy_child_skeleton_not_the_damaged_whole(tmp_path):
    """Promotion must copy the placement whose bytes actually answered, even when two names claim the same view."""
    from ouroboros import headless

    parent, task = tmp_path / "canonical", "damaged"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = _view(_transcript(2))
    ref = obs.write_shared_blob(child, payload, {})
    with gzip.open(ref["path"], "wb") as handle:
        handle.write(b'{"damaged": true}')
    promoted, state = obs.promote_child_task_refs(parent, child, task, {"trace_refs": {"timeout_repeat": {"first": ref}}})
    assert (state["status"], state["pending_refs"]) == ("complete", []), state
    assert packs.blob_bytes(child, {**ref, "path": ""}) == _json_bytes(payload)
    parent_ref = promoted["trace_refs"]["timeout_repeat"]["first"]
    assert not pathlib.Path(parent_ref["path"]).exists()
    shutil.rmtree(child)
    assert obs.read_blob_ref(parent, parent_ref, raw_bytes=True) == _json_bytes(payload)


def test_a_parent_skeleton_missing_a_part_regains_it_from_the_child(tmp_path):
    """The parent holds a view's skeleton but lost one part: the walk carries the part, checks the whole again
    after that write and completes without rewriting the skeleton."""
    from ouroboros import headless

    parent, task = tmp_path / "canonical", "regained"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = _view(_transcript(2))
    ref = obs.write_shared_blob(child, payload, {})
    row = {"trace_refs": {"timeout_repeat": {"first": ref}}}
    assert obs.promote_child_task_refs(parent, child, task, row)[1]["status"] == "complete"
    skeleton = packs.shared_placement_path(parent, ref["sha256"])
    inode = skeleton.stat().st_ino
    lost = parent / "observability" / "blobs" / f"{token_digests(_skeleton(parent, ref))[-1]}.json.gz"
    lost.unlink()
    _promoted, state = obs.promote_child_task_refs(parent, child, task, row)
    assert (state["status"], state["pending_refs"]) == ("complete", []), state
    assert lost.is_file() and skeleton.stat().st_ino == inode, "the part is carried; the parent's skeleton stays"
    shutil.rmtree(child)
    assert packs.blob_bytes(parent, {**ref, "path": ""}) == _json_bytes(payload)


# ---- a part's redaction is worked out once (``redaction.part_fact``; K3) ---------------------------------------

SECRET = "ghp_" + "syntheticfixture0123456789" * 2


def _secret_view() -> dict:
    """Redaction fires inside parts (a token, a secret-named key, a nested block), in the skeleton and in a tool's
    schema; one secret is split across two messages, which no rule reads across."""
    messages = _transcript(2) + [
        {"role": "tool", "tool_call_id": "s", "content": f"token: {SECRET}", "api_key": SECRET},
        {"role": "assistant", "content": [{"type": "text", "text": f"Authorization: Bearer {SECRET}"},
                                          {"type": "text", "text": "plain"}]},
        {"role": "user", "content": "the token is ghp_"}, {"role": "user", "content": "syntheticfixture0123456789" * 2},
    ]
    login = {"type": "function", "function": {"name": "login", "parameters": {"type": "object", "properties": {
        "api_key": {"type": "string", "default": "sk-" + "a" * 30}, "page_token": {"type": "string"}}}}}
    return {**_view(messages, tools=TOOLS[:3] + [login]), "authorization": f"Bearer {SECRET}"}


def _scanned(payload, facts) -> tuple:
    from ouroboros.context_timing import measured_sections, section_spans

    with measured_sections():
        result = obs.redact_projection(payload, facts=facts)
        return result, section_spans()["work"].get("secret_scan", 0)


@pytest.mark.parametrize("payload", [_secret_view(), _view(_transcript(3))], ids=["secrets", "public"])
def test_a_view_redacted_by_parts_is_the_whole_walk_byte_for_byte_cold_and_warm(payload):
    whole = obs.redact_projection(payload)
    facts: dict = {}
    cold, scanned = _scanned(payload, facts)
    warm, rescanned = _scanned(payload, facts)
    for parts in (cold, warm):
        assert _json_bytes(parts.value) == _json_bytes(whole.value)
        assert parts.manifest() == whole.manifest(), "the same rules fired at the same paths, in walk order"
    elements = {_json_bytes(e) for e in payload["messages"] + payload["tools"]}
    assert scanned == sum(map(len, elements)) and rescanned == 0, "each distinct part once, then never again"
    assert whole.value["messages"][-2:] == payload["messages"][-2:], "a secret split across two parts stays unread"


def test_the_same_bytes_under_a_credential_named_parent_are_another_fact():
    element = {"note": "plain example value 12345"}
    payload = {"type": "object", "properties": {"api_key": {"type": "array", "examples": [element]}},
               "messages": [element]}
    facts: dict = {}
    parts = obs.redact_projection(payload, facts=facts)
    whole = obs.redact_projection(payload)
    assert _json_bytes(parts.value) == _json_bytes(whole.value) and parts.manifest() == whole.manifest()
    assert parts.value["messages"] == [element], "public where its parent is ordinary"
    assert parts.value["properties"]["api_key"]["examples"][0]["note"].startswith("***REDACTED["), "masked here"
    assert len({key[0] for key in facts}) == 1 and {key[1] for key in facts} == {False, True}


def test_changed_bytes_are_worked_out_again():
    payload = _view(_transcript(2))
    facts: dict = {}
    obs.redact_projection(payload, facts=facts)
    known = len(facts)
    edited = copy.deepcopy(payload)
    edited["messages"][1]["content"] += "!"  # send_messages is the same list: one changed part
    result, scanned = _scanned(edited, facts)
    assert len(facts) == known + 1 and scanned == len(_json_bytes(edited["messages"][1]))
    assert _json_bytes(result.value) == _json_bytes(obs.redact_projection(edited).value)


@pytest.mark.parametrize("names", [["api_key", "password"], ["password", "api_key"]])
def test_a_schema_in_another_key_order_keeps_the_whole_walk_s_records(names):
    """A part's fact is held per its bytes in their own order: a schema with secret defaults, met first in one order of
    its properties and then in the other, is reported in the order of the walk that met it, as the whole walk does."""
    def request(order):
        properties = {name: {"type": "string", "default": "sk-" + name * 6} for name in order}
        return {"tools": [{"type": "function", "function": {"name": "connect", "parameters": {"type": "object",
                                                                                              "properties": properties}}}]}

    facts: dict = {}
    obs.redact_projection(request(list(reversed(names))), facts=facts)  # the other order is met first
    current = request(names)
    reused, whole = obs.redact_projection(current, facts=facts), obs.redact_projection(current)
    assert reused.value == whole.value and reused.manifest() == whole.manifest()


@pytest.mark.parametrize("odd", ["mixed", object()], ids=["json_value", "no_json_form"])
def test_a_part_with_keys_of_mixed_types_is_redacted_as_the_whole_walk(tmp_path, odd):
    """A part whose keys have no sorted form, even with a value that has no JSON form at all, is walked as the whole
    is: the redaction by parts never serializes it to count, and writing its request record raises nothing."""
    payload = {"messages": [{"role": "user", "content": "plain", 1: odd, "token": "sk-" + "a" * 40}], "tools": []}
    facts: dict = {}
    assert obs.redact_projection(payload, facts=facts).manifest() == obs.redact_projection(payload).manifest()
    assert obs.redact_projection(payload, facts=facts).value == obs.redact_projection(payload).value
    assert obs.persist_call(tmp_path, task_id="odd", call_id="c", call_type="llm_request", payload=payload)


@pytest.mark.parametrize("umask", [0o022, 0o077], ids=["umask_022", "umask_077"])
@pytest.mark.parametrize("count", [2, 80])
def test_shared_publication_prepares_directories_once_per_operation(tmp_path, monkeypatch, count, umask):
    """Actual mkdir/chmod traffic stays constant and every part ends private, whatever the install's umask: a new
    file is moded at most once, an existing private one only checked
    (POSIX), and an existing file of any other mode repaired. The two folders likewise: setting a mode they already
    have would lock every other work out of the one folder of loose bodies, once for each body."""
    mkdir, chmod = pathlib.Path.mkdir, obs.os.chmod
    directories, modes = [], []

    def make_directory(path, *args, **kwargs):
        directories.append(path)
        return mkdir(path, *args, **kwargs)

    def private_mode(path, mode, *args, **kwargs):
        modes.append((pathlib.Path(path), mode))
        return chmod(path, mode, *args, **kwargs)

    # Precreate the test root so recursive mkdir setup does not enter the comparison; wide, whatever umask runs the test.
    (tmp_path / "observability" / "blobs").mkdir(parents=True)
    for folder in ("observability", "observability/blobs"):
        chmod(tmp_path / folder, 0o755)
    monkeypatch.setattr(pathlib.Path, "mkdir", make_directory)
    monkeypatch.setattr(obs.os, "chmod", private_mode)
    payload = {"messages": [{"role": "user", "content": f"message {i} Ω"} for i in range(count)]}
    blobs, widened, previous = tmp_path / "observability" / "blobs", "", obs.os.umask(umask)
    try:
        for publication in ("new", "present", "widened"):
            if publication == "widened":
                widened = sorted(path.name for path in blobs.glob("*.json.gz"))[0]
                chmod(blobs / widened, 0o644)
            directories.clear()
            modes.clear()
            parts = {}
            ref = obs.write_shared_blob(tmp_path, payload, parts)
            assert len(directories) == 2 + (publication == "new"), directories  # and the folder new files are staged in
            folders = 2 if publication == "new" or not obs.posix_private_modes_supported() else 0
            assert sum(mode == obs._PRIVATE_DIR_MODE for _path, mode in modes) == folders, "a private folder is only checked"
            assert all(stat.S_IMODE(path.stat().st_mode) == obs._PRIVATE_DIR_MODE or
                       not obs.posix_private_modes_supported() for path in (blobs, blobs.parent))
            assert len(parts) == count
            moded = [path.name for path, mode in modes if mode == obs._PRIVATE_FILE_MODE and path.is_relative_to(blobs)]
            if not obs.posix_private_modes_supported():
                pass  # Windows reports a writable file as 0666 whatever chmod set: the counts below are POSIX facts
            elif publication == "new":  # at most each new file's temporary (parts, envelope), once, before it gets its name
                assert len(set(moded)) == len(moded) <= count + 1 and all(".gz.tmp." in name for name in moded), moded
            else:
                assert moded == ([widened] if widened else []), "a present private file is only checked"
            assert all(stat.S_IMODE((blobs / f"{digest}.json.gz").stat().st_mode) == obs._PRIVATE_FILE_MODE or
                       not obs.posix_private_modes_supported() for digest in parts)
            assert packs.blob_bytes(tmp_path, ref) == obs._json_bytes(payload)
    finally:
        obs.os.umask(previous)


@pytest.mark.skipif(not obs.posix_private_modes_supported(), reason="POSIX file modes")
def test_a_present_part_is_repaired_to_the_exact_private_mode_and_a_private_one_only_looked_at(tmp_path, monkeypatch):
    """The private mode is exact: a present part whose mode differs from it only in a special bit is repaired, as a
    widened one is; a part already private is only looked at."""
    dest, chmod, calls = tmp_path / "part.json.gz", obs.os.chmod, []
    assert obs._publish_blob_file(dest, b"part")
    monkeypatch.setattr(obs.os, "chmod", lambda path, mode, *a, **k: calls.append(mode) or chmod(path, mode, *a, **k))
    assert not obs._publish_blob_file(dest, b"part") and calls == []
    chmod(dest, 0o4600)
    assert stat.S_IMODE(dest.stat().st_mode) == 0o4600
    assert not obs._publish_blob_file(dest, b"part") and calls == [obs._PRIVATE_FILE_MODE]
    assert stat.S_IMODE(dest.stat().st_mode) == obs._PRIVATE_FILE_MODE


def test_part_batches_prepare_each_root_and_count_only_new_bytes(tmp_path):
    from ouroboros.context_timing import measured_sections, section_spans

    raw = obs._json_bytes({"content": "same bytes Ω"})
    digest = hashlib.sha256(raw).hexdigest()
    for root in (tmp_path / "one", tmp_path / "two"):
        with measured_sections():
            ref = obs.write_parts(root, {digest: raw})[digest]
            assert section_spans()["work"]["new_parts"] == len(raw)
        assert packs.blob_bytes(root, ref) == raw
        with measured_sections():
            assert obs.write_parts(root, {digest: raw})[digest] == ref
            assert section_spans()["work"].get("new_parts", 0) == 0
    assert obs.write_parts(tmp_path / "unused", {}) == {}
    assert not (tmp_path / "unused").exists()
