"""A retention walk orders packed reads and avoids decoding the same parts for each shared view."""

import gzip
import hashlib
import json
import pathlib

import pytest

from ouroboros import evidence_packs as packs
from ouroboros import evidence_part_cache, headless, source_retention
from ouroboros import observability as obs
from ouroboros.evidence_part_cache import PackedPartReplay, PartCache
from ouroboros.shared_values import token_digests, tokenize
from ouroboros.task_results import write_task_result
from tests import _legacy_packs as legacy
from tests._packed_read_probe import count_decoding, count_packed_reads, release_pack_readers
from tests._store_shared import remove_store_tree
from tests.test_evidence_packs import _blob

MEMBERS = 24


@pytest.fixture
def root(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    packs._READERS.clear()
    yield data
    release_pack_readers(tmp_path)
    packs._READERS.clear()


def _packed_task(root, task="packed-walk", *, untagged=False):
    """A retained child whose calls name members in the opposite of pack order (the packer stores smallest first)."""
    child = headless.prepare_task_drive(root, task, "empty")
    calls = []
    for index in range(MEMBERS):
        body = hashlib.sha256(str(index).encode()).hexdigest() * (900 - 30 * index)
        call_id, payload = f"call_{index:02d}", {"result": body}
        if untagged:
            ref = obs.write_blob(child, payload)
            assert "task_id" not in ref
            manifest = obs.write_call_manifest(child, task_id=task, call_id=call_id,
                                               manifest={"call_type": "tool_call", "full_payload_ref": ref})
            calls.append({"manifest_ref": manifest})
        else:
            calls.append(obs.persist_call(child, task_id=task, call_id=call_id, call_type="tool_call", payload=payload))
    legacy.as_an_earlier_body_wrote_it(child)  # the bodies an earlier body packed
    write_task_result(child, task, "completed", result="saved answer", artifact_status="ready")
    assert legacy.pack_settled(child)["packed"] == 1
    assert not any((child / "observability" / "blobs").glob("*.gz"))
    return task, child, calls


def _walk(root, child, task):
    state = {"schema_version": 1, "status": "complete", "promoted_ref_count": 0, "promoted_source_handle_count": 0,
             "pending_refs": [], "unavailable_refs": []}
    with obs.child_ref_promotion_scope(), source_retention.retention_walk(root, child, state) as walk:
        walk.inventory(task)
    return state


def _raw_total(root, task):
    return next(sidecar["raw_total"] for _path, sidecar in packs.list_sidecars(root) if sidecar["task_id"] == task)


def _proven(state):
    assert state["status"] == "complete" and not state["unavailable_refs"] and not state["pending_refs"], state


def _drain_views(root, child, task, refs, *, demand=None):
    state = {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}
    with source_retention.retention_walk(root, child, state) as walk:
        for ref in refs:
            walk.reference(ref, task, "call_request")
        if demand is not None:
            walk.reference(demand, task, "response_ref")
        walk.drain()
    _proven(state)


@pytest.mark.parametrize("untagged", [False, True], ids=["tagged", "legacy-untagged"])
@pytest.mark.parametrize("parent_packs", [False, True], ids=["no-parent-packs", "active-packed-replay"])
def test_many_members_cost_one_pass_over_the_pack(root, tmp_path, monkeypatch, untagged, parent_packs):
    task, child, calls = _packed_task(root, untagged=untagged)
    if parent_packs:
        legacy.index(root, *legacy.write_pack(root, "unrelated", 1, [legacy.member(b'{"unrelated": true}')]))
    decoding = count_decoding(monkeypatch)
    reads = count_packed_reads(monkeypatch)
    state = _walk(root, child, task)
    _proven(state)
    assert state["promoted_ref_count"] >= MEMBERS
    assert decoding["starts"] <= 2, decoding  # the first open and at most one wrap, never one per member
    assert decoding["decoded"] <= 2 * _raw_total(child, task), decoding
    if untagged:
        assert len(reads) == MEMBERS and set(reads.values()) == {1}, reads
    for call in calls:
        manifest = obs.read_call_manifest_ref(root, call["manifest_ref"], task_id=task)
        if untagged:
            assert "task_id" not in manifest["full_payload_ref"]
        assert obs.read_blob_ref(root, manifest["full_payload_ref"])


def test_legacy_whole_witness_rechecks_the_selected_pack_file(root, monkeypatch):
    part = legacy.member(b'{"exact": "old bytes"}')
    pack, sidecar = legacy.write_pack(root, "older", 1, [part])
    row = {**sidecar["members"][0], "task_id": "older", "generation": 1}
    read = evidence_part_cache.LegacyWholeRead(packs.member_bytes)
    calls = count_packed_reads(monkeypatch)
    assert read.capture(pack, row, False) == part["data"]
    assert read.reselect(pack, row, True) == part["data"]
    assert calls == {(pack.name, 0): 1}
    release_pack_readers(root)
    pack.write_bytes(b"the same name now contains an invalid stream")
    with pytest.raises(packs.EvidenceCorrupt):
        read.reselect(pack, row, True)
    assert calls == {(pack.name, 0): 2}


def test_legacy_declared_parts_reselect_child_index_without_decoding_twice(root, monkeypatch):
    task = "legacy-parts"
    legacy.index(root, *legacy.write_pack(root, "archived-earlier", 1, [legacy.member(b'{"unrelated": true}')]))
    child = headless.prepare_task_drive(root, task, "empty")
    parts = {}
    payload = {"messages": [{"content": "archived element " + str(i) * 65536} for i in range(4)]}
    ref = obs.write_shared_blob(child, payload, parts)
    assert "task_id" not in ref and all("task_id" not in one for one in parts.values())
    manifest = obs.write_call_manifest(child, task_id=task, call_id="old", manifest={
        "call_type": "llm_request", "full_payload_ref": ref, "shared_parts": list(parts.values()),
    })
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    assert legacy.pack_settled(child)["packed"] == 1
    _sidecar, placement = next(iter(packs.list_sidecars(child)))
    keys = {part["sha256"]: (packs.pack_name(task, 1), part["offset"]) for part in placement["members"]}
    reads = count_packed_reads(monkeypatch)
    _proven(_walk(root, child, task))
    assert all(reads[keys[digest]] == 1 for digest in parts), reads
    release_pack_readers(child)
    remove_store_tree(child)
    assert obs.read_call_manifest_ref(root, manifest, task_id=task)["full_payload_ref"] == ref
    assert obs.read_blob_ref(root, {**ref, "path": ""}) == payload
    for message in payload["messages"]:
        raw = obs._json_bytes(message)
        assert packs.blob_bytes(root, parts[hashlib.sha256(raw).hexdigest()]) == raw


def test_the_same_walk_in_reference_order_rewinds_for_every_member(root, tmp_path, monkeypatch):
    """Control: the fixture must be able to show the cost the ordering removes."""
    task, child, _calls = _packed_task(root)
    monkeypatch.setattr(source_retention.RetentionWalk, "_position", lambda self, node, **_: ())
    decoding = count_decoding(monkeypatch)
    _proven(_walk(root, child, task))
    assert decoding["starts"] >= MEMBERS / 2, decoding
    assert decoding["decoded"] >= 4 * _raw_total(child, task), decoding


def test_damaged_pack_stays_unavailable_and_is_not_served_to_the_next_carrier(root, tmp_path):
    task, child, _calls = _packed_task(root)
    pack = packs.packs_dir(child) / packs.pack_name(task, 1)
    data = bytearray(pack.read_bytes())
    data[len(data) // 2] ^= 0xFF
    pack.write_bytes(bytes(data))
    state = _walk(root, child, task)
    assert state["unavailable_refs"], state
    assert state["status"] != "complete" or state["unavailable_refs"]


def test_read_position_names_only_what_a_read_would_decode(root, tmp_path):
    task, child, _calls = _packed_task(root)
    _path, sidecar = next(iter(packs.list_sidecars(child)))
    member = next(item for item in sidecar["members"] if item["kind"] == "json")
    assert packs.read_position(child, sha256=member["sha256"], kind="json") == (
        str(packs.packs_dir(child) / packs.pack_name(task, 1)), int(member["offset"]))
    assert packs.read_position(child, sha256="0" * 64, kind="json") is None
    loose = _blob(child, b'{"loose": true}')
    assert packs.read_position(child, sha256=loose["sha256"], kind="json") == ()
    assert packs.read_position(tmp_path, sha256=member["sha256"], kind="json") is None  # another root holds nothing


def test_discovery_behind_the_sweep_waits_for_the_next_forward_pass(tmp_path):
    walk = source_retention.RetentionWalk(tmp_path / "parent", tmp_path / "child", {})
    positions = {}
    walk._position = lambda node, **_: positions[node["key"]]

    def queue(key, position):
        positions[key] = position
        walk.order.enqueue({"key": key, "kind": "blob", "ref": {}, "task_id": "task"})

    queue("high", ("pack", 300))
    queue("low", ("pack", 100))

    def take():
        return walk.order.take(walk._position, lambda _: ())

    assert take()[0]["key"] == "low"
    queue("behind", ("pack", 50))  # the cursor is past it: decoding it now would rewind
    queue("ahead", ("pack", 200))
    assert [take()[0]["key"] for _ in range(3)] == ["ahead", "high", "behind"]
    assert take() == (None, ())


def test_a_view_skeleton_still_follows_its_packed_parts(tmp_path):
    walk = source_retention.RetentionWalk(tmp_path / "parent", tmp_path / "child", {})
    positions = {"skeleton": (), "part": ("pack", 10)}
    walk._position = lambda node, **_: positions[node["key"]]
    for key in positions:
        walk.order.enqueue({"key": key, "kind": "blob", "ref": {}, "task_id": "task"})
    assert [walk.order.take(walk._position, lambda _: ())[0]["key"] for _ in range(2)] == ["part", "skeleton"]


def test_new_drain_orders_known_checkpoints_and_hints_each_loose_batch(tmp_path, monkeypatch):
    walk = source_retention.RetentionWalk(tmp_path, tmp_path, {})
    packs.packs_dir(tmp_path).mkdir(parents=True)  # this fixture models an available archive with synthetic offsets
    seen, hinted = [], []

    def queue(key, offset=None, kind="blob"):
        walk.order.enqueue({"key": key, "ref": {"kind": "json", "key": key}, "task_id": "task", "kind": kind,
                            "carrier": "call_request",
                            "position": ("pack", offset) if offset is not None else ()})

    def consume(node, _data):
        seen.append(node["key"])
        if node["key"] == "two":
            queue("late", 20, "source")
        elif node["key"] == "late":
            queue("three")

    def hints(_root, loose, *_args, **_kwargs):
        hinted.extend(ref["key"] for _, ref in loose)
        return ()

    walk._position = lambda node, **_: node["position"]
    walk._read_source = lambda node: (None, None)
    walk._blob = walk._source = consume
    monkeypatch.setattr(packs, "loose_view_part_hints", hints)
    queue("one")
    walk.drain()
    queue("low", 0, "source")
    queue("high", 40)
    queue("two")
    walk.drain()
    assert seen == ["one", "low", "high", "two", "late", "three"]
    assert hinted == ["one", "two", "three"]


def test_without_packs_retention_does_not_read_positions_for_container_or_loose_rows(root, monkeypatch):
    task = "without-packs"
    child = headless.prepare_task_drive(root, task, "empty")
    private = obs.write_blob(child, {"answer": "task row"}, task_id=task)
    legacy_ref = obs.write_blob(child, {"answer": "legacy gzip"})
    obs.write_call_manifest(child, task_id=task, call_id="mixed", manifest={
        "call_type": "tool_call", "full_payload_ref": private, "redacted_projection_ref": legacy_ref,
    })
    assert not any(packs.packs_dir(where).exists() for where in (root, child))
    monkeypatch.setattr(packs, "read_position", lambda *a, **kw: pytest.fail("no archive needs ordering hints"))
    _proven(_walk(root, child, task))
    assert obs.container_blob_bytes(root, private) == obs._json_bytes({"answer": "task row"})
    assert obs.read_blob_ref(root, {**legacy_ref, "path": ""}) == {"answer": "legacy gzip"}


def test_two_carriers_of_one_member_read_it_once(root, tmp_path, monkeypatch):
    task, child, calls = _packed_task(root)
    # The same blob, reached through a second carrier (a shared part), sorts next to its first read.
    path = child / "observability" / "calls" / task / "call_00.json"
    manifest = json.loads(path.read_text())
    manifest["shared_parts"] = [manifest["full_payload_ref"]]
    path.write_text(json.dumps(manifest))
    reads = count_packed_reads(monkeypatch)
    _proven(_walk(root, child, task))
    assert reads and max(reads.values()) == 1, reads


def test_views_reassembled_after_the_sweep_decode_each_shared_part_once(root, tmp_path, monkeypatch):
    """A retained request view names many parts; hundreds of views share them. Reassembling them part by part was the
    bulk of the cost on a real 4.5 GB pack: every repeat of a small part rewinds past the checkpoint prefix."""
    settled = [{"role": "user", "content": f"Shared turn {index} " + "x" * 2000} for index in range(MEMBERS)]
    view = {"messages": settled}
    obs.persist_call(root, task_id="settled", call_id="llm_1_request", call_type="llm_request", payload=view)
    legacy.as_an_earlier_body_wrote_it(root)  # the bodies an earlier body packed
    write_task_result(root, "settled", "completed", result="saved answer", artifact_status="ready")
    assert legacy.pack_settled(root)["packed"] == 1
    task = "promoted"
    child = headless.prepare_task_drive(root, task, "empty")
    views = [{"messages": [*settled, {"role": "user", "content": f"Question {index}"}]} for index in range(8)]
    for index, payload in enumerate(views):
        obs.persist_call(child, task_id=task, call_id=f"llm_{index}_request", call_type="llm_request", payload=payload)
    reads = count_packed_reads(monkeypatch)
    decoding = count_decoding(monkeypatch)
    _proven(_walk(root, child, task))
    assert reads and set(reads.values()) == {1}, reads
    assert decoding["starts"] <= 2, decoding


def test_a_part_cached_for_one_root_never_answers_for_another(root, tmp_path):
    """A child's copy of a part must not satisfy a check of whether the parent holds it."""
    from ouroboros.shared_values import token_digests

    other = tmp_path / "other"
    other.mkdir()
    messages = [{"role": "user", "content": f"turn {index} " + "x" * 300} for index in range(4)]
    ref = obs.write_shared_blob(root, {"messages": messages}, {})
    digest = token_digests(packs.read_loose_gzip(packs.shared_placement_path(root, ref["sha256"])))[0]
    lost = root / "observability" / "blobs" / f"{digest}.json.gz"
    raw = packs.read_loose_gzip(lost)
    _blob(other, raw)
    lost.unlink()
    whole = {**ref, "path": ""}
    with packs.part_cache_scope():
        assert packs.shared_part_reader(other)(digest) == raw
        with pytest.raises(FileNotFoundError):
            packs.blob_bytes(root, whole)
        _blob(root, raw)
        assert packs.shared_part_reader(root)(digest) == raw
        lost.unlink()
        assert packs.blob_bytes(root, whole)


def test_a_carrier_claiming_another_size_is_checked_by_its_own_read(root, tmp_path):
    """Two carriers name one packed member and the later one claims a size the bytes lack. The read that verified
    the member for the first carrier never vouches for the second: it is read and checked itself, so it stays
    unavailable, as when every carrier was read alone."""
    task = "packed-claims"
    child = headless.prepare_task_drive(root, task, "empty")
    named = obs.persist_call(child, task_id=task, call_id="call_00", call_type="tool_call",
                             payload={"result": "y" * 4000})
    ref = obs.read_call_manifest_ref(child, named["manifest_ref"], task_id=task)["full_payload_ref"]
    wrong = {**ref, "size": int(ref["size"]) + 1}
    # Smaller, so it packs first: the sweep discovers the wrong carrier there, and it sorts right after the member's
    # own carrier (queued earlier), the order a forward sweep reads them in.
    namer = obs.persist_call(child, task_id=task, call_id="call_01", call_type="tool_call",
                             payload={"source_ref": wrong})
    namer_ref = obs.read_call_manifest_ref(child, namer["manifest_ref"], task_id=task)["full_payload_ref"]
    assert obs.read_blob_ref(child, namer_ref) == {"source_ref": wrong}
    legacy.as_an_earlier_body_wrote_it(child)  # the bodies an earlier body packed
    write_task_result(child, task, "completed", result="saved answer", artifact_status="ready")
    assert legacy.pack_settled(child)["packed"] == 1
    state = _walk(root, child, task)
    assert [fact.get("size") for fact in state["unavailable_refs"]] == [wrong["size"]], state
    assert json.loads(packs.blob_bytes(root, {**ref, "path": ""})) == {"result": "y" * 4000}


def test_members_sharing_an_offset_are_each_read_as_themselves(root, tmp_path):
    """An empty member takes no bytes, so the member after it starts at the same offset: one (pack, offset) is not
    one member. A carrier of each gets its own member's bytes."""
    task = "packed-empty"
    child = headless.prepare_task_drive(root, task, "empty")
    empty = obs.write_blob_bytes(child, b"", kind="txt")
    # The manifest keeps the empty member in the pack; the payload names it, so the walk meets it right after
    # reading the payload, the smallest other member, at the empty member's offset.
    call = obs.persist_call(child, task_id=task, call_id="call_00", call_type="tool_call",
                            payload={"source_ref": empty}, manifest={"empty_ref": empty})
    payload = obs.read_call_manifest_ref(child, call["manifest_ref"], task_id=task)["full_payload_ref"]
    assert obs.read_blob_ref(child, payload) == {"source_ref": empty}
    legacy.as_an_earlier_body_wrote_it(child)  # the bodies an earlier body packed
    write_task_result(child, task, "completed", result="saved answer", artifact_status="ready")
    assert legacy.pack_settled(child)["packed"] == 1
    _path, sidecar = next(iter(packs.list_sidecars(child)))
    offsets = {(member["sha256"], member["kind"]): member["offset"] for member in sidecar["members"]}
    assert offsets[(empty["sha256"], "txt")] == offsets[(payload["sha256"], "json")], sidecar["members"]
    _proven(_walk(root, child, task))
    assert packs.blob_bytes(root, {**empty, "path": ""}) == b""


def test_a_part_offered_again_is_counted_once():
    """Promotion of a part's provenance neither doubles its charge nor drops known taskless proof on a later offer."""
    cache = PartCache(10)
    part, neighbor = ("root", "a"), ("root", "b")
    cache.put(part, b"12345")
    cache.put(neighbor, b"1234")
    assert cache.get(part, taskless=True) is None
    cache.put(part, b"12345", taskless=True)
    cache.put(part, b"12345")
    assert cache.size == sum(len(raw) for raw, _ in cache.parts.values()) == 9
    assert (cache.get(part, taskless=True), cache.get(neighbor)) == (b"12345", b"1234")


def test_a_response_two_carriers_read_apart_is_counted_once_by_the_part_cache(root, tmp_path, monkeypatch):
    """Two carriers name one packed response and another read comes between them, so each reads it and offers it to
    the walk's part cache. The second offer replaces the first: the cache's bound keeps counting its real bytes."""
    settled = obs.persist_call(root, task_id="settled", call_id="call_00", call_type="tool_call",
                               payload={"answer": "z" * 3000})
    legacy.as_an_earlier_body_wrote_it(root)  # the bodies an earlier body packed
    write_task_result(root, "settled", "completed", result="saved answer", artifact_status="ready")
    assert legacy.pack_settled(root)["packed"] == 1
    ref = obs.read_call_manifest_ref(root, settled["manifest_ref"], task_id="settled")["full_payload_ref"]
    task = "two-carriers"
    child = headless.prepare_task_drive(root, task, "empty")
    # The same response at the canonical address and at the one a child drive writes: two carriers, one member.
    at_child = {**ref, "path": str(child / "observability" / "blobs" / f"{ref['sha256']}.json.gz")}
    for index, carried in enumerate((ref, at_child)):
        obs.persist_call(child, task_id=task, call_id=f"call_{index:02d}", call_type="tool_call",
                         payload={"response_ref": carried})
    offers, put = [], PartCache.put

    def accounted(cache, key, raw, **kwargs):
        offers.append(key in cache.parts)
        put(cache, key, raw, **kwargs)
        assert cache.size == sum(len(part) for part, _ in cache.parts.values()), (cache.size, offers)

    monkeypatch.setattr(PartCache, "put", accounted)
    _proven(_walk(root, child, task))
    assert True in offers, offers  # the second carrier's read offered the cached response again


def test_a_held_catalog_neither_stalls_nor_disorders_a_walk_over_its_own_packed_members(root, tmp_path, monkeypatch):
    """Another process may hold the packs catalog's lock while a walk runs. The ordering hint never waits for it, and it
    and the reads of a task's own packed members name that task, so its own sidecars answer them: the walk keeps its
    one forward pass over the pack, verifies and retains every member, and no request for the lock asks to wait."""
    import threading

    from ouroboros import store

    task, child, calls = _packed_task(root)
    held, release, waits, walker = threading.Event(), threading.Event(), [], threading.get_ident()

    def hold():
        with store.name_lock(child, packs.INDEX_LOCK_NAME, timeout_sec=5):
            held.set()
            release.wait(600)

    real_lock = store.name_lock

    def name_lock(where, name, *args, **kwargs):
        if name == packs.INDEX_LOCK_NAME and threading.get_ident() == walker:
            waits.append(kwargs.get("timeout_sec"))
        return real_lock(where, name, *args, **kwargs)

    holder = threading.Thread(target=hold, name="packer-holds-index")
    holder.start()
    try:
        assert held.wait(5)
        monkeypatch.setattr(store, "name_lock", name_lock)
        decoding = count_decoding(monkeypatch)
        state = _walk(root, child, task)
    finally:
        release.set()
        holder.join(10)
    _proven(state)
    assert decoding["starts"] <= 2 and decoding["decoded"] <= 2 * _raw_total(child, task), decoding
    assert max(waits, default=0) == 0, waits
    for call in calls:
        manifest = obs.read_call_manifest_ref(root, call["manifest_ref"], task_id=task)
        assert obs.read_blob_ref(root, manifest["full_payload_ref"])


def test_bytes_beside_their_producer_are_read_there_before_the_canonical_catalog(root, tmp_path, monkeypatch):
    """A carrier may name the canonical address of bytes that still lie only beside their producer (a promoted
    manifest's projection does). The read takes that loose copy before any root's packs: the canonical catalog is
    asked by the ordering hint and the destination's proof (``_blob``: only the parent's own bytes prove it holds
    them), neither of which waits for it, never by the read."""
    obs.persist_call(root, task_id="settled", call_id="call_00", call_type="tool_call", payload={"answer": "packed"})
    legacy.as_an_earlier_body_wrote_it(root)  # the bodies an earlier body packed
    write_task_result(root, "settled", "completed", result="saved answer", artifact_status="ready")
    assert legacy.pack_settled(root)["packed"] == 1  # the canonical root has packs and a catalog
    task = "beside"
    child = headless.prepare_task_drive(root, task, "empty")
    loose = _blob(child, json.dumps({"result": "only beside the producer " + "z" * 600}).encode())
    canonical = {**loose, "path": str(root / "observability" / "blobs" / pathlib.Path(loose["path"]).name)}
    obs.persist_call(child, task_id=task, call_id="call_00", call_type="tool_call", payload={"response_ref": canonical})
    opened, reads, phase, real = [], [], [""], packs.open_index

    def counted(where, *args, **kwargs):
        opened.append((phase[0], str(where)))
        return real(where, *args, **kwargs)

    def during(name, method):
        def step(walk, node, **options):
            phase[0] = name
            try:
                answer = method(walk, node, **options)
            finally:
                phase[0] = ""
            if name == "read" and node["kind"] == "blob":
                reads.append((node["ref"]["sha256"], str(answer[0][1])))
                origin, physical, _, taskless = answer[0][2]
                assert physical == answer[0][1] and origin == answer[1]
                if node["ref"]["sha256"] == loose["sha256"]:
                    assert origin == child and taskless
            return answer
        return step

    monkeypatch.setattr(packs, "open_index", counted)
    monkeypatch.setattr(source_retention.RetentionWalk, "_position",
                        during("hint", source_retention.RetentionWalk._position))
    monkeypatch.setattr(source_retention.RetentionWalk, "_read_source",
                        during("read", source_retention.RetentionWalk._read_source))
    _proven(_walk(root, child, task))
    assert (loose["sha256"], loose["path"]) in reads, reads
    assert [where for when, where in opened if when == "read"] == [], opened  # the read asked no catalog
    assert ("", str(root)) in opened, opened  # the destination proofs still ask the canonical one
    assert packs.blob_bytes(root, {**loose, "path": ""}) == packs.read_loose_gzip(pathlib.Path(loose["path"]))


def test_a_root_that_cannot_answer_now_leaves_the_order_hint_to_the_next_root(root, tmp_path):
    """The ordering hint asks the parent, then the child. A parent whose catalog cannot answer now passes the
    question on, and the child's own sidecar names where its packed member lies; when both roots answer, the
    parent's answer still comes first."""
    import threading

    from ouroboros import store

    obs.persist_call(root, task_id="settled", call_id="call_00", call_type="tool_call", payload={"answer": "packed"})
    legacy.as_an_earlier_body_wrote_it(root)  # the bodies an earlier body packed
    write_task_result(root, "settled", "completed", result="saved answer", artifact_status="ready")
    assert legacy.pack_settled(root)["packed"] == 1  # the parent has packs and a catalog
    task, child, _calls = _packed_task(root)
    _path, sidecar = next(iter(packs.list_sidecars(child)))
    member = next(item for item in sidecar["members"] if item["kind"] == "json")
    ref = {"sha256": member["sha256"], "kind": "json", "size": int(member["size"])}
    node = {"kind": "blob", "task_id": task, "ref": ref}
    walk = source_retention.RetentionWalk(root, child, {})
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=5):
            held.set()
            release.wait(600)

    holder = threading.Thread(target=hold, name="parent-catalog-held")
    holder.start()
    try:
        assert held.wait(5)
        with pytest.raises(packs.EvidenceUnavailable):
            packs.read_position(root, sha256=ref["sha256"], kind="json", task_id=task)
        assert walk._position(node) == (str(packs.packs_dir(child) / packs.pack_name(task, 1)), int(member["offset"]))
    finally:
        release.set()
        holder.join(10)
    raw = packs.blob_bytes(child, {**ref, "encoding": "gzip"}, task_id=task)
    pack, copied = legacy.write_pack(root, "parent-copy", 1, [legacy.member(raw)])
    legacy.index(root, pack, copied)  # the parent's packed copy, indexed beside its other packs; no loose copy left
    assert walk._position(node) == (str(pack), int(copied["members"][0]["offset"]))


def _legacy_parent_parts(root, *, wide=False):
    # Keep backward seeks outside even CPython 3.14's 128 KiB buffer, without relying on the size of the prefix.
    width = 384 * 1024 if wide else 6100
    messages = [{"role": "user", "content": str(n) * (width + n * 300)} for n in range(8)]
    parts = [legacy.member(obs._json_bytes(message)) for message in messages]
    pack_paths = []
    for generation in range(2):
        prefix_bytes = b"p" * ((512 * 1024 if wide else 32000) + generation)
        prefix_sha = hashlib.sha256(prefix_bytes).hexdigest()
        prefix = legacy.member(prefix_bytes, path=f"source_handles/context_checkpoints/fill-{prefix_sha}.txt")
        pack, sidecar = legacy.write_pack(root, "earlier", generation + 1, [prefix, *parts[generation::2]])
        assert not sidecar.get("xz_frames")
        first, *members = sidecar["members"]
        assert (first["path"], first["offset"]) == (prefix["path"], 0)
        assert members[0]["offset"] == len(prefix_bytes)
        assert [member["sha256"] for member in members] == [part["sha256"] for part in parts[generation::2]]
        legacy.index(root, pack, sidecar)
        pack_paths.append(pack)
    return messages, parts, pack_paths


def _seed_legacy_view(parent, child, messages, index):
    payload = {"fixture": index, "messages": messages}
    shaped = tokenize(payload, obs._json_bytes)
    sha256, size = shaped.whole_digest()
    for root in (parent, child):
        path = packs.shared_placement_path(root, sha256)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(shaped.skeleton))
    ref = {"path": str(child / "observability" / "blobs" / f"{sha256}.json.gz"), "sha256": sha256,
           "size": size, "kind": "json", "encoding": "gzip"}
    return ref, shaped.whole()


@pytest.mark.parametrize("with_declared_parts", [False, True])
@pytest.mark.parametrize("first_child_only", [False, True])
def test_unlisted_parts_of_many_loose_views_get_one_ordered_sweep(root, monkeypatch, with_declared_parts, first_child_only):
    messages, parts, _ = _legacy_parent_parts(root, wide=True)
    task = "unlisted-walk"
    child = headless.prepare_task_drive(root, task, "empty")
    new = {"role": "user", "content": "Unlisted new turn beside the producer"}
    new_digest = hashlib.sha256(obs._json_bytes(new)).hexdigest()
    for number in range(4):
        ordered = list(reversed(messages)) if number % 2 == 0 else messages[1:] + messages[:1]
        if first_child_only and number == 0:
            ordered.insert(0, new)
        obs.persist_call(child, task_id=task, call_id=f"llm_{number}_request", call_type="llm_request",
                         payload={"messages": ordered + ([{"content": "child only"}] if number == 3 else []),
                                  "fixture": number})
    legacy.as_an_earlier_body_wrote_it(child)
    # Keep either no declarations or one in the middle of each generation. In the mixed case a late warm-only
    # pass would have to rewind past the declarations to reach the earlier hints, regardless of skeleton order.
    archived = {part["sha256"] for part in parts}
    declared = {part["sha256"] for part in parts[4:6]} if with_declared_parts else set()
    checks = []
    for number in range(4):
        path = obs.call_manifest_path(child, task, f"llm_{number}_request")
        manifest = json.loads(path.read_bytes())
        manifest["shared_parts"] = [part for part in manifest.get("shared_parts", [])
                                    if part["sha256"] != new_digest
                                    and (part["sha256"] not in archived or part["sha256"] in declared)]
        if number == 0:
            assert {part["sha256"] for part in manifest["shared_parts"]} == declared
        path.write_text(json.dumps(manifest), encoding="utf-8")
        ref = manifest["full_payload_ref"]
        skeleton = packs.shared_placement_path(child, ref["sha256"])
        if number == 0:
            # The first demanded view visits each generation from the largest member to the smallest.
            assert token_digests(packs.read_loose_gzip(skeleton)) == (
                ([new_digest] if first_child_only else []) + [part["sha256"] for part in reversed(parts)])
        checks.append((ref, packs.blob_bytes(child, ref, task_id=task)))
        if number % 2 == 0 and not (first_child_only and number == 0):
            destination = packs.shared_placement_path(root, ref["sha256"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(skeleton.read_bytes())
        elif number == 0:
            assert not packs.shared_placement_path(root, ref["sha256"]).exists()
            assert packs.read_position(root, sha256=new_digest, kind="json", task_id=task) is None

    reads = count_packed_reads(monkeypatch)
    decoding = count_decoding(monkeypatch)
    _proven(_walk(root, child, task))
    assert decoding["starts"] == 2, decoding  # one decoder per generation; demand consumes verified placements
    assert len(reads) == len(parts) and set(reads.values()) == {1}, reads
    extent = sum(row["raw_total"] for _, row in packs.list_sidecars(root))
    assert decoding["decoded"] == extent, decoding
    release_pack_readers(root)
    for ref, raw in checks:
        assert packs.blob_bytes(root, {**ref, "path": ""}, task_id=task) == raw


@pytest.mark.parametrize("miss", ["complete", "incomplete", "legacy_fault", "busy", "no_index", "own_sidecar"])
def test_only_a_confirmed_part_miss_lets_later_hints_run(root, monkeypatch, miss):
    from ouroboros import store

    task = "part-miss"
    child = headless.prepare_task_drive(root, task, "empty")
    first, last = (legacy.member(obs._json_bytes({"content": text})) for text in ("child only", "archived"))
    for part in (first, last):
        _blob(child, part["data"])
    pack, sidecar = legacy.write_pack(root, task, 1, [last])
    if miss != "no_index":
        legacy.index(root, pack, sidecar)
    if miss in {"incomplete", "legacy_fault"}:
        key = "sidecar_error_names" if miss == "incomplete" else "sidecar_errors"
        value = "older.members.json" if miss == "incomplete" else "evidence_corrupt: unreadable sidecar older.members.json"
        with packs.open_index(root, write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, json.dumps([value])))
    if miss == "own_sidecar":
        (pack.parent / packs.sidecar_name(task, 1)).write_bytes(b"unreadable own generation")
    opens, open_index = [], packs.open_index

    def counted(where, **kwargs):
        opens.append((where, kwargs))
        if miss == "busy":
            raise store.StoreBusy("busy synthetic index", reason="contention")
        return open_index(where, **kwargs)

    monkeypatch.setattr(packs, "open_index", counted)
    reads = count_packed_reads(monkeypatch)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        _read_part_hints(root, task, [first["sha256"], last["sha256"]])
    assert reads == ({(pack.name, 0): 1} if miss == "complete" else {}), reads
    assert opens == ([(root, {"wait_sec": 0, "observe": False})]
                     if miss not in {"no_index", "own_sidecar"} else []), opens
    assert not (pack.parent / packs.DAMAGED_MARK).exists()


@pytest.mark.parametrize("unresolved", ["oversize", "no_twin"])
def test_incomplete_skeleton_does_not_prefetch_a_later_view_before_ascending_demand(root, monkeypatch, unresolved):
    messages, parts, paths = _legacy_parent_parts(root, wide=True)
    task = "oversize-skeleton"
    child = headless.prepare_task_drive(root, task, "empty")
    for part in parts[::2] if unresolved == "oversize" else parts[2::2]:
        _blob(child, part["data"])
    views = [_seed_legacy_view(root, child, messages[:4:2], "x" * packs.READ_CHUNK if unresolved == "oversize" else 0),
             _seed_legacy_view(root, child, messages[4::2], 1)]
    first, second = (packs.shared_placement_path(root, ref["sha256"]) for ref, _ in views)
    assert (len(packs.read_loose_gzip(first)) > packs.READ_CHUNK) == (unresolved == "oversize")
    assert len(packs.read_loose_gzip(second)) < packs.READ_CHUNK
    pack = paths[0]
    sidecar = next(row for _, row in packs.list_sidecars(root) if row["generation"] == 1)
    offsets = [member["offset"] for member in sidecar["members"][1:]]
    assert len(offsets) == 4 and offsets[2] - offsets[0] > 256 * 1024

    reads, decoding = count_packed_reads(monkeypatch), count_decoding(monkeypatch)
    _drain_views(root, child, task, (ref for ref, _ in views))
    assert decoding["starts"] == 1, decoding  # warming offsets 2 and 3 first forces a prefix replay
    assert list(reads.items()) == [((pack.name, offset), 1) for offset in offsets], reads
    for ref, raw in views:
        assert packs.blob_bytes(root, {**ref, "path": ""}, task_id=task) == raw


@pytest.mark.parametrize("old_index", [False, True])
def test_a_late_first_use_joins_the_sweep_after_many_small_skeletons(root, monkeypatch, old_index):
    task = "late-unlisted-part"
    child = headless.prepare_task_drive(root, task, "empty")
    low, high = {"content": "a" * (384 << 10)}, {"content": "b" * (385 << 10)}
    parts = [legacy.member(obs._json_bytes(message)) for message in (low, high)]
    demand = legacy.member(b"p" * (386 << 10), kind="txt")
    pack, sidecar = legacy.write_pack(root, "earlier", 1, [*parts, demand])
    legacy.index(root, pack, sidecar)
    if old_index:
        with packs.open_index(root, write=True) as conn:
            conn.execute("DROP TABLE xz_frames")
        # A legacy one-stream pack large enough to ask the index whether it has any frame starts.
        monkeypatch.setattr(packs, "XZ_FRAME_BYTES", sidecar["raw_total"] - 1)
    for part in parts:
        _blob(child, part["data"])  # cheap reloads, but only after the parent has independently verified its member
    views = [_seed_legacy_view(root, child, [message], f"{n}:" + "x" * (64 << 10))
             for n, message in enumerate([high] * 9 + [low])]
    limit = 512 << 10
    lengths = [len(packs.read_loose_gzip(packs.shared_placement_path(root, ref["sha256"]))) for ref, _ in views]
    assert max(lengths) < limit < sum(lengths[:-1]) and len(views) < limit // 2048
    offsets = [member["offset"] for member in sidecar["members"]]
    assert not sidecar.get("xz_frames") and offsets[0] == 0 and offsets[1] > 256 << 10
    assert sum(lengths) < offsets[2]
    demand_ref = {key: demand[key] for key in ("sha256", "kind", "size")} | {
        "encoding": "gzip", "path": str(root / "observability" / "blobs" / f"{demand['sha256']}.txt.gz")}
    monkeypatch.setattr(evidence_part_cache, "PART_CACHE_BYTES", limit)
    reads, decoding = count_packed_reads(monkeypatch), count_decoding(monkeypatch)
    _drain_views(root, child, task, (ref for ref, _ in views), demand=demand_ref)  # no part declarations
    # Capping the sum of raw skeleton bytes at the cache limit sees only high. Demand for low then rewinds.
    assert decoding["starts"] == 1, decoding
    assert list(reads.items()) == [((pack.name, offset), 1) for offset in offsets], reads
    assert not (packs.packs_dir(root) / packs.DAMAGED_MARK).exists()
    for ref, raw in views:
        assert packs.blob_bytes(root, {**ref, "path": ""}) == raw
    assert packs.blob_bytes(root, demand_ref, task_id=task) == demand["data"]


def test_late_frame_origin_does_not_pay_for_more_loose_headers(root, monkeypatch):
    from ouroboros.evidence_xz import frame_map

    task, limit = "frame-lookahead", 64 << 10
    child = headless.prepare_task_drive(root, task, "empty")
    message = {"content": "f" * (8 << 10)}
    part, demand = legacy.member(obs._json_bytes(message)), legacy.member(b"d" * (16 << 10), kind="txt")
    pad = b"p" * (510 << 10)
    checkpoint = legacy.member(pad, path=f"source_handles/context_checkpoints/pad-{hashlib.sha256(pad).hexdigest()}.txt")
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 512 << 10)
    monkeypatch.setattr(evidence_part_cache, "PART_CACHE_BYTES", limit)
    pack, sidecar = legacy.write_pack(root, "earlier", 1, [checkpoint, part, demand])
    legacy.index(root, pack, sidecar)
    _, part_row, demand_row = sidecar["members"]
    _, frame = frame_map(sidecar)  # two real streams; both requested members near the start of the second
    assert frame[0] == part_row["offset"] and 0 < demand_row["offset"] - frame[0] < limit < demand_row["offset"]
    _blob(child, part["data"])
    views = [_seed_legacy_view(root, child, [message], str(n) * width)
             for n, width in enumerate((0, 40 << 10, 40 << 10))]
    demand_ref = {key: demand_row[key] for key in ("sha256", "kind", "size")} | {
        "encoding": "gzip", "path": str(root / "observability" / "blobs" / f"{demand['sha256']}.txt.gz")}
    decoding = count_decoding(monkeypatch)
    headers, confined_opens = [], []
    skeleton_hint, member_bytes = evidence_part_cache.LooseViewHintBatch.skeleton, packs.member_bytes

    def read_hint(batch, digest, bound):
        raw = skeleton_hint(batch, digest, bound)
        headers.append(len(raw))
        return raw

    def read(path, row, **kwargs):
        if (opener := kwargs.get("_hint_opener")) is None:
            return member_bytes(path, row, **kwargs)

        def opened():
            confined_opens.append((path, row["offset"], row["frame"]))
            return opener()

        raw = member_bytes(path, row, **{**kwargs, "_hint_opener": opened})
        assert raw == part["data"] and hashlib.sha256(raw).hexdigest() == part["sha256"]
        return raw

    monkeypatch.setattr(evidence_part_cache.LooseViewHintBatch, "skeleton", read_hint)
    monkeypatch.setattr(packs, "member_bytes", read)
    _drain_views(root, child, task, (ref for ref, _ in views), demand=demand_ref)
    assert sum(headers) == limit and confined_opens == [(pack, part_row["offset"], frame)]
    assert decoding["starts"] == 1 and 0 < decoding["decoded"] < frame[0], decoding
    for ref, raw in views:
        assert packs.blob_bytes(root, {**ref, "path": ""}, task_id=task) == raw
    assert packs.blob_bytes(root, demand_ref, task_id=task) == demand["data"]


@pytest.mark.parametrize("loose_checkpoints", [False, True])
def test_checkpoints_discovered_by_successive_loose_bodies_use_one_ordered_pass(root, monkeypatch, loose_checkpoints):
    from ouroboros.artifacts import actor_source_reference, read_actor_source_bytes, store_actor_source_bytes

    task = "late-checkpoints"
    child = headless.prepare_task_drive(root, task, "empty")
    bodies = [b"Earlier checkpoint", b"Later checkpoint"]
    args = [dict(category="context_checkpoints", source_id=f"point-{n}", data=body, extension="txt")
            for n, body in enumerate(bodies)]
    refs = [actor_source_reference(**row) for row in args]
    first = obs.persist_call(child, task_id=task, call_id="call_00", call_type="tool_call",
                             payload={"result": "ordinary prose " * 28000})
    for number, ref in enumerate(reversed(refs), 1):
        obs.persist_call(child, task_id=task, call_id=f"call_0{number}", call_type="tool_call",
                         payload={"source_ref": ref})
    legacy.as_an_earlier_body_wrote_it(child)
    first_ref = obs.read_call_manifest_ref(child, first["manifest_ref"], task_id=task)["full_payload_ref"]
    path = pathlib.Path(first_ref["path"])
    packed_body = packs.read_loose_gzip(path)
    path.unlink()
    # Both backward steps exceed CPython's decoder buffer. The two loose bodies ask for high and then low.
    pad = b"p" * (384 * 1024)
    filler = legacy.member(pad, path=f"source_handles/context_checkpoints/pad-{hashlib.sha256(pad).hexdigest()}.txt")
    low, high = (legacy.member(body, path=ref["path"]) for body, ref in zip(bodies, refs))
    pack, sidecar = legacy.write_pack(root, task, 1, [low, filler, high, legacy.member(packed_body)])
    legacy.index(root, pack, sidecar)
    assert not sidecar.get("xz_frames") and len(packed_body) > 256 * 1024
    if loose_checkpoints:
        for row in args:
            store_actor_source_bytes(root, task, **row, loose=True)

    reads = count_packed_reads(monkeypatch)
    decoding = count_decoding(monkeypatch)
    state = _walk(root, child, task)
    _proven(state)
    assert state["call_inventory_preserved"] and state["promoted_source_handle_count"] == 2
    order = [sidecar["members"][-1]["offset"]]
    if not loose_checkpoints:
        order.extend(sidecar["members"][i]["offset"] for i in (0, 2))
    assert list(reads.items()) == [((pack.name, offset), 1) for offset in order], reads
    assert decoding["starts"] == (1 if loose_checkpoints else 2), decoding
    assert [read_actor_source_bytes(root, task, ref, retained=False) for ref in refs] == bodies


def test_repeated_packed_parts_larger_than_cache_reuse_child_after_eviction_and_next_drain(root, monkeypatch):
    messages, parts, _ = _legacy_parent_parts(root)
    task = "evicted-walk"
    child = headless.prepare_task_drive(root, task, "empty")
    for part in parts:
        _blob(child, part["data"])
    views = [_seed_legacy_view(root, child, messages[n:] + messages[:n], n) for n in range(6)]
    limit = 24 * 1024
    assert max(part["size"] for part in parts) < limit < sum(part["size"] for part in parts)
    monkeypatch.setattr(evidence_part_cache, "PART_CACHE_BYTES", limit)
    opened = count_decoding(monkeypatch)
    state = {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}
    with source_retention.retention_walk(root, child, state) as walk:
        for ref, _ in views[:5]:
            walk.reference(ref, task, "call_request")
        walk.drain()
        assert opened["starts"] == 2, opened
        before = dict(opened)
        walk.reference(views[-1][0], task, "call_request")
        walk.drain()
        assert opened == before, opened  # no raw cache survives the previous drain
    _proven(state)
    for ref, raw in views:
        assert packs.blob_bytes(root, {**ref, "path": ""}) == raw


def test_reloaded_part_skips_gzip_within_a_drain_but_not_placement_lookup(root, monkeypatch):
    task = "refill-walk"
    child = headless.prepare_task_drive(root, task, "empty")
    part = legacy.member(b'{"value":1}')
    pack, sidecar = legacy.write_pack(root, "older", 1, [part])
    legacy.index(root, pack, sidecar)
    _blob(child, part["data"])
    ref = {key: part[key] for key in ("sha256", "kind", "size")} | {"encoding": "gzip"}
    replay = PackedPartReplay(root, child)
    reads = count_packed_reads(monkeypatch)

    with packs.part_cache_scope(packed_only=True, replay=replay):
        assert packs.blob_bytes(root, ref, task_id=task, _part="record") == part["data"]
    assert reads == {(pack.name, 0): 1}

    gzip_opens, index_opens = [], []
    gzip_file, open_index = gzip.GzipFile, packs.open_index

    def open_gzip(*args, **kwargs):
        if kwargs.get("fileobj") is not None:
            gzip_opens.append(True)  # the reload's admitted, already opened descriptor; no hints in this test
        return gzip_file(*args, **kwargs)

    def open_catalog(*args, **kwargs):
        index_opens.append(kwargs.get("observe", True))
        return open_index(*args, **kwargs)

    monkeypatch.setattr(gzip, "GzipFile", open_gzip)
    monkeypatch.setattr(packs, "open_index", open_catalog)
    for expected in (1, 2):
        with packs.part_cache_scope(packed_only=True, replay=replay):
            read = packs.shared_part_reader(root, task_id=task)
            for _ in range(2):
                assert read(part["sha256"]) == part["data"]
            assert len(gzip_opens) == expected
            assert index_opens == [True] * (2 * expected)  # even a cached reload needs the selected placement
    assert reads == {(pack.name, 0): 1}


@pytest.mark.parametrize("has_body", [False, True])
def test_child_skeleton_warms_unless_the_parent_container_holds_that_body(root, monkeypatch, has_body):
    messages, parts, _ = _legacy_parent_parts(root)
    task = "mixed-walk"
    child = headless.prepare_task_drive(root, task, "empty")
    ref, whole = _seed_legacy_view(root, child, messages, 0)
    packs.shared_placement_path(root, ref["sha256"]).unlink()
    for part in parts:
        _blob(child, part["data"])
    stored = obs.write_blob_bytes(root, whole if has_body else b'{"unrelated":true}', task_id=task)
    assert not pathlib.Path(stored["path"]).exists()  # the addressed body really lives in a container
    assert obs.container_blob_bytes(root, stored, task_id=task) is not None
    warmed, member_bytes = [], packs.member_bytes

    def read(pack, member, **kwargs):
        if kwargs.get("_hint_opener") is not None:
            warmed.append(member["sha256"])
        return member_bytes(pack, member, **kwargs)

    monkeypatch.setattr(packs, "member_bytes", read)
    _drain_views(root, child, task, (ref,))
    assert set(warmed) == (set() if has_body else {part["sha256"] for part in parts})
    assert packs.blob_bytes(root, {**ref, "path": ""}, task_id=task) == whole


@pytest.mark.parametrize("child_plain", [False, True])
def test_parent_sqlite_view_blocks_later_warming_even_with_child_plain(root, monkeypatch, child_plain):
    from ouroboros import task_source_store as tss

    task = "sqlite-before-loose"
    child = headless.prepare_task_drive(root, task, "empty")
    low, high = {"content": "a" * 8192}, {"content": "z" * (385 << 10)}
    early, late = {"messages": [low]}, {"messages": [high]}
    first, last = (legacy.member(obs._json_bytes(message)) for message in (low, high))
    pack, sidecar = legacy.write_pack(root, "earlier", 1, [first, legacy.member(b"p" * (384 << 10), "txt"), last])
    legacy.index(root, pack, sidecar)
    high_offset = sidecar["members"][-1]["offset"]
    assert high_offset > (256 << 10) and sidecar["members"][0]["offset"] == 0
    early_ref = obs.write_shared_blob(root, early, {first["sha256"]: first}, task_id=task)
    late_ref = obs.write_shared_blob(child, late, {})  # child has the gzip twin for the later hint
    if child_plain:
        _blob(child, obs._json_bytes(early))
    container = tss.call_container_path(root, task)
    body = obs.call_body_name(early_ref["sha256"], "json")
    assert tss.get_source_info(root, task, body + ".shared", container_path=container)
    assert tss.get_source_info(root, task, obs.call_body_name(first["sha256"], "json"), container_path=container) is None
    assert not pathlib.Path(early_ref["path"]).exists() and not packs.shared_placement_path(root, early_ref["sha256"]).exists()
    reads, decoding = count_packed_reads(monkeypatch), count_decoding(monkeypatch)
    _drain_views(root, child, task, (early_ref, late_ref))
    assert list(reads.items()) == [((pack.name, offset), 1) for offset in (0, high_offset)], reads
    assert decoding["starts"] == 1, decoding  # V6 warmed high then rewound to splice the parent row
    for ref, payload in ((early_ref, early), (late_ref, late)):
        assert packs.blob_bytes(root, {**ref, "path": ""}, task_id=task) == obs._json_bytes(payload)


@pytest.mark.parametrize("all_contained", [False, True])
def test_loose_view_hints_warm_only_parts_not_in_the_parent_container(root, monkeypatch, all_contained):
    messages, parts, paths = _legacy_parent_parts(root, wide=True)
    task = "mixed-parts"
    child = headless.prepare_task_drive(root, task, "empty")
    ref, whole = _seed_legacy_view(root, child, messages, 0)
    ref["task_id"] = task  # the legacy placement has a task-scoped reader for private parts
    packs.shared_placement_path(root, ref["sha256"]).unlink()
    for part in parts:
        _blob(child, part["data"])
    for part in (parts if all_contained else parts[::2]):
        stored = obs.write_blob_bytes(root, part["data"], task_id=task)
        assert not pathlib.Path(stored["path"]).exists()
        assert obs.container_blob_bytes(root, stored, task_id=task) == part["data"]
    warmed, member_bytes = [], packs.member_bytes

    def read(pack, member, **kwargs):
        if kwargs.get("_hint_opener") is not None:
            warmed.append((pack, member["sha256"]))
        return member_bytes(pack, member, **kwargs)

    monkeypatch.setattr(packs, "member_bytes", read)
    decoding = count_decoding(monkeypatch)
    state = {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}
    with source_retention.retention_walk(root, child, state) as walk:
        walk.reference(ref, task, "call_request")
        walk.drain()
    _proven(state)
    assert decoding["starts"] == (0 if all_contained else 1), decoding
    assert warmed == ([] if all_contained else [(paths[1], part["sha256"]) for part in parts[1::2]])
    assert packs.blob_bytes(root, {**ref, "path": ""}) == whole


@pytest.mark.parametrize("same_task", [True, False], ids=["same-task", "other-task"])
def test_queued_hint_does_not_decode_a_part_that_demand_has_cached(root, monkeypatch, same_task):
    task = "warm-after-demand"
    child = headless.prepare_task_drive(root, task, "empty")
    part = legacy.member(b'{"value":1}')
    _blob(child, part["data"])
    pack, sidecar = legacy.write_pack(root, "older", 1, [part])
    legacy.index(root, pack, sidecar)
    reads = count_packed_reads(monkeypatch)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        (_, warm), = packs.packed_part_hints(root, task, {part["sha256"]}, check_open=lambda: None)
        owner = task if same_task else "other-task"
        stored = obs.write_blob_bytes(root, part["data"], task_id=owner)
        loose = pathlib.Path(stored["path"])
        assert not loose.exists()
        stat_path = pathlib.Path.stat

        def reject_loose(path, *args, **kwargs):
            assert not path.is_relative_to(loose.parent), path
            return stat_path(path, *args, **kwargs)

        with monkeypatch.context() as paths:
            paths.setattr(pathlib.Path, "stat", reject_loose)
            assert packs.shared_part_reader(root, task_id=owner)(part["sha256"]) == part["data"]
            assert packs.active_part_cache.get().size == 0  # the container only cancels its own hint
            warm()
    assert reads == ({} if same_task else {(pack.name, 0): 1}), reads


@pytest.mark.parametrize("consumer", ["splice", "record", "carry"])
def test_direct_warm_moves_only_when_demand_selects_the_foreign_pack(root, monkeypatch, consumer):
    task = "consume-warm"
    child = headless.prepare_task_drive(root, task, "empty")
    message = {"content": "retained text"}
    part = legacy.member(obs._json_bytes(message))
    ref = {key: part[key] for key in ("sha256", "kind", "size")} | {"encoding": "gzip"}
    _blob(child, part["data"])
    pack, sidecar = legacy.write_pack(root, "foreign", 1, [part])
    legacy.index(root, pack, sidecar)
    view = tokenize({"messages": [message]}, obs._json_bytes)
    digest, size = view.whole_digest()
    obs._store_bodies(root, task, {obs.call_body_name(digest, "json", shared=True): view.skeleton})
    container_ref = obs._blob_ref(root, digest, "json", size, task, shared=True)
    reads, catalog, open_index = count_packed_reads(monkeypatch), [], packs.open_index

    def counted(*args, **kwargs):
        catalog.append(kwargs.get("observe", True))
        return open_index(*args, **kwargs)

    monkeypatch.setattr(packs, "open_index", counted)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        _read_part_hints(root, task, {part["sha256"]})
        cache = packs.active_part_cache.get()
        key = (str(root.resolve()), part["sha256"])
        assert cache.get(key) is None and cache.size == part["size"]
        read = packs.shared_part_reader(root, task_id=task)
        if consumer == "record":
            assert packs.blob_bytes(root, ref, task_id=task, _part="record") == part["data"]
        elif consumer == "carry":
            assert read(part["sha256"]) == part["data"]
            walk = source_retention.RetentionWalk(root, child, {})
            assert walk._carry_parts(view.skeleton, task) == 0  # the parent pack, not the child gzip, proved custody
            assert (part["sha256"], "json", task) in walk.parent_proven
        else:
            assert read(part["sha256"]) == part["data"]
        assert cache.get(key) == part["data"] and cache.size == part["size"]
        for _ in range(3):
            assert read(part["sha256"]) == part["data"]
            assert obs.container_blob_bytes(root, container_ref) == view.whole()
    assert catalog == [False, True] + [True] * (consumer == "carry")  # each fresh check still selects its placement
    assert reads == {(pack.name, 0): 1}


@pytest.mark.parametrize("promoted", [False, True])
def test_changed_pack_cannot_consume_a_direct_warm_or_prove_custody(root, monkeypatch, promoted):
    task = "stale-warm"
    child = headless.prepare_task_drive(root, task, "empty")
    part = legacy.member(b'{"value":1}')
    _blob(child, part["data"])
    pack, sidecar = legacy.write_pack(root, "foreign", 1, [part])
    legacy.index(root, pack, sidecar)
    reads = count_packed_reads(monkeypatch)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        _read_part_hints(root, task, {part["sha256"]})
        read = packs.shared_part_reader(root, task_id=task)
        if promoted:
            assert read(part["sha256"]) == part["data"]
        release_pack_readers(root)
        pack.write_bytes(b"changed XZ stream")
        with pytest.raises(packs.EvidenceCorrupt):
            packs.blob_bytes(root, {**part, "encoding": "gzip"}, task_id=task, _part="check")
        if not promoted:
            with pytest.raises(packs.EvidenceCorrupt):
                read(part["sha256"])
            assert packs.active_part_cache.get().get((str(root.resolve()), part["sha256"])) is None
    assert sum(reads.values()) >= 2


def test_a_loose_splice_resolves_its_cache_root_once(root, monkeypatch):
    messages = [{"content": str(n)} for n in range(4)]
    ref, whole = _seed_legacy_view(root, root, messages, 0)
    realpath, paths = packs.os.path.realpath, []

    def observed(path, *args, **kwargs):
        if pathlib.Path(path) == root:
            paths.append(path)
        return realpath(path, *args, **kwargs)

    with packs.part_cache_scope():
        read = packs.shared_part_reader(root)
        for message in messages:
            raw = obs._json_bytes(message)
            assert read(_blob(root, raw)["sha256"]) == raw
        monkeypatch.setattr(packs.os.path, "realpath", observed)
        assert packs.blob_bytes(root, {**ref, "path": ""}) == whole
    assert paths == [root]


@pytest.mark.parametrize("contended", [False, True])
def test_skeleton_lookahead_batches_both_names_and_stops_at_unresolved_view(root, monkeypatch, contended):
    from ouroboros import task_source_store as tss

    task = "batched-hints"
    child = headless.prepare_task_drive(root, task, "empty")
    first, late = ({"content": text} for text in ("first", "late"))
    parts = [legacy.member(obs._json_bytes(message)) for message in (first, late)]
    pack, sidecar = legacy.write_pack(root, "foreign", 1, parts)
    legacy.index(root, pack, sidecar)
    for part in parts:
        _blob(child, part["data"])
    refs = [_seed_legacy_view(root, child, [first if n < 129 else late], n)[0] for n in range(130)]
    for ref in refs:
        packs.shared_placement_path(root, ref["sha256"]).unlink()
    stop = refs[128]
    stop_name = obs.call_body_name(stop["sha256"], "json", shared=True)
    obs._store_bodies(root, task, {stop_name: packs.read_loose_gzip(packs.shared_placement_path(child, stop["sha256"]))})
    needles = {obs.call_body_name(ref["sha256"], "json", shared=flag) for ref in refs for flag in (False, True)}
    calls, real = [], tss.active_source_path_hints

    def probe(drive, owner, paths, **kwargs):
        if needles.intersection(paths):
            calls.append((drive, set(paths)))
            if contended and stop_name in paths:
                raise tss.ContainerLockBusy("busy synthetic container")
        return real(drive, owner, paths, **kwargs)

    monkeypatch.setattr(tss, "active_source_path_hints", probe)
    reads = count_packed_reads(monkeypatch)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        views = ((task, ref) for ref in refs)
        hints = packs.loose_view_part_hints(root, views, set(), demand=((), None), identity=None, check_open=lambda: None)
        for _, warm in sorted(hints, key=lambda pair: pair[0]):
            warm()
    assert [len(names) for drive, names in calls if drive == root] == [256, 4]
    assert len(calls) == 2 and set.union(*(names for _, names in calls)) == needles
    # The old writer sorts by size; the first view's part need not be at offset zero.
    first_offset = next(row["offset"] for row in sidecar["members"] if row["sha256"] == parts[0]["sha256"])
    assert reads == {(pack.name, first_offset): 1}


def test_a_new_publication_basis_replaces_the_obsolete_walk_in_its_outer_memo(root):
    import weakref

    child = headless.prepare_task_drive(root, "publication-basis", "empty")
    basis = {}
    with obs.child_ref_promotion_scope():
        with source_retention.retention_walk(root, child, basis) as first:
            retired = weakref.ref(first)
            with source_retention.retention_walk(root, child, basis) as nested:
                assert nested is first
        with source_retention.retention_walk(root, child, basis) as same:
            assert same is first  # passes of this preparation share their proof
        del first, nested, same
        with source_retention.retention_walk(root, child, {}) as changed:
            assert retired() is None  # a second basis does not keep both otherwise bounded proof tables
            assert changed.state is not basis


def test_container_fallback_keeps_its_full_part_budget(root, monkeypatch):
    messages = [{"role": "user", "content": f"turn {n} " + "q" * 200} for n in range(8)]
    parts = [legacy.member(obs._json_bytes(message)) for message in messages]
    pack, sidecar = legacy.write_pack(root, "earlier", 1, parts)
    legacy.index(root, pack, sidecar)
    task = "container-walk"
    child = headless.prepare_task_drive(root, task, "empty")
    payload = {"messages": messages}
    entry = obs.persist_call(child, task_id=task, call_id="llm_0_request", call_type="llm_request", payload=payload)
    assert not list((child / "observability" / "blobs").glob("*.json.gz"))
    # The same payload can be in the ordinary cache for both roots. Another proof table here does nothing
    # for the taskless request made by a missing SQLite row, but can evict the bytes before it needs them.
    monkeypatch.setattr(evidence_part_cache, "PART_CACHE_BYTES", 2 * sum(part["size"] for part in parts))
    reads = count_packed_reads(monkeypatch)
    _proven(_walk(root, child, task))
    assert len(reads) == len(parts) and set(reads.values()) == {1}, reads
    manifest = obs.read_call_manifest_ref(root, entry["manifest_ref"], task_id=task)
    assert obs.read_blob_ref(root, manifest["full_payload_ref"], task_id=task) == payload


def test_sqlite_views_reuse_evicted_parts_from_the_selected_shared_index(root, monkeypatch):
    task = "sqlite-evicted-parts"
    child = headless.prepare_task_drive(root, task, "empty")
    messages = [{"content": str(n) * ((8 << 10) + n)} for n in range(3)]
    parts = [legacy.member(obs._json_bytes(message)) for message in messages]
    pack, sidecar = legacy.write_pack(root, "earlier", 1, parts)
    legacy.index(root, pack, sidecar)
    for part in parts:
        _blob(child, part["data"])
    limit = 16 << 10
    assert max(part["size"] for part in parts) < limit < sum(part["size"] for part in parts)
    monkeypatch.setattr(evidence_part_cache, "PART_CACHE_BYTES", limit)
    reads = count_packed_reads(monkeypatch)
    state = {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}
    with source_retention.retention_walk(root, child, state) as walk:
        for pos in range(2):
            view = tokenize({"messages": messages, "view": pos}, obs._json_bytes)
            digest, size = view.whole_digest()
            name = obs.call_body_name(digest, "json", shared=True)
            obs._store_bodies(child, task, {name: view.skeleton})
            ref = obs._blob_ref(child, digest, "json", size, task, shared=True)
            walk.reference(ref, task, "call_request")
            walk.drain()
    _proven(state)
    with packs.part_cache_scope(packed_only=True, replay=walk._packed_replay):
        def no_own_sidecars(*_args, **_kwargs):
            pytest.fail("a SQLite splice fell back through a task-specific sidecar")

        monkeypatch.setattr(packs, "_own_placements", no_own_sidecars)
        assert obs.container_blob_bytes(root, ref) == view.whole()
    assert reads == {(pack.name, row["offset"]): 1 for row in sidecar["members"]}, reads


@pytest.mark.parametrize("fitting", [False, True])
def test_container_carry_keeps_direct_index_bytes_for_repeated_tokens(root, monkeypatch, fitting):
    task = "unlisted-container-parts"
    child = headless.prepare_task_drive(root, task, "empty")
    messages = [{"content": str(n) * ((8 << 10) + n)} for n in range(3)]
    parts = [legacy.member(obs._json_bytes(message)) for message in messages]
    pack, sidecar = legacy.write_pack(root, "earlier", 1, parts)
    legacy.index(root, pack, sidecar)
    for part in parts:
        _blob(child, part["data"])
    limit = (64 if fitting else 16) << 10
    monkeypatch.setattr(evidence_part_cache, "PART_CACHE_BYTES", limit)
    views = []
    for pos in range(2):
        view = tokenize({"messages": [*messages, messages[-1]], "view": pos}, obs._json_bytes)
        digest, size = view.whole_digest()
        obs._store_bodies(child, task, {obs.call_body_name(digest, "json", shared=True): view.skeleton})
        views.append((obs._blob_ref(child, digest, "json", size, task, shared=True), view.whole()))

    reads, opens, open_index = count_packed_reads(monkeypatch), [], packs.open_index

    def counted(where, **kwargs):
        if where == root and kwargs.get("observe", True):
            opens.append(where)
        return open_index(where, **kwargs)

    monkeypatch.setattr(packs, "open_index", counted)
    _drain_views(root, child, task, (ref for ref, _ in views))
    # Two absent destination bodies, three carry checks, then (only when evicted) four fallback lookups per view.
    assert len(opens) == (5 if fitting else 13), opens
    assert reads == {(pack.name, row["offset"]): 1 for row in sidecar["members"]}, reads
    release_pack_readers(root)
    for ref, raw in views:
        assert obs.container_blob_bytes(root, ref) == raw


@pytest.mark.parametrize("prior_read", ["carry", "warm-carry", "loose-splice", "declared"])
def test_own_sidecar_bytes_do_not_answer_a_taskless_sqlite_lookup(root, monkeypatch, prior_read):
    task = "sidecar-only-carry"
    child = headless.prepare_task_drive(root, task, "empty")
    message = {"content": "Only a task's sidecar locates this part"}
    part = legacy.member(obs._json_bytes(message))
    pack, _ = legacy.write_pack(root, task, 1, [part])  # this task can find its own pack, but there is no shared index
    if prior_read == "warm-carry":
        _blob(child, part["data"])  # a real loose twin makes the speculative warm reachable
    view = tokenize({"messages": [message]}, obs._json_bytes)
    digest, size = view.whole_digest()
    obs._store_bodies(root, task, {obs.call_body_name(digest, "json", shared=True): view.skeleton})
    ref = obs._blob_ref(root, digest, "json", size, task, shared=True)
    state = {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}
    walk = source_retention.RetentionWalk(root, child, state)
    reads = count_packed_reads(monkeypatch)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        cache, key = packs.active_part_cache.get(), (str(root.resolve()), part["sha256"])
        if prior_read == "warm-carry":
            _read_part_hints(root, task, [part["sha256"]])
            assert reads == {(pack.name, 0): 1}
            assert cache.get(key) is None and cache.size == part["size"]
        if prior_read in {"carry", "warm-carry"}:
            assert walk._carry_parts(view.skeleton, task) == 0  # a loose scoped view can use this proof
            assert (part["sha256"], "json", task) in walk.parent_proven
        elif prior_read == "loose-splice":
            loose, whole = _seed_legacy_view(root, root, [message], 0)
            assert packs.blob_bytes(root, loose, task_id=task) == whole
        else:
            declared = obs._blob_ref(root, part["sha256"], "json", part["size"], task)
            walk.reference(declared, task, "response_ref")
            walk.drain()
            _proven(state)
        if prior_read != "carry":
            assert cache.get(key) == part["data"] and cache.size == part["size"]
        assert reads == {(pack.name, 0): 1}  # in the warm case the carry selected the already decoded member
        with pytest.raises(packs.EvidenceUnavailable):
            obs.container_blob_bytes(root, ref)


@pytest.mark.parametrize("layout", ["indexed", "warm-indexed", "own-only", "own-only-refused"])
def test_container_carry_selects_the_index_before_trying_the_parent_own_sidecar(root, monkeypatch, layout):
    import errno

    from ouroboros import task_source_store as tss

    task = "carry-own-index"
    child = headless.prepare_task_drive(root, task, "empty")
    message = {"content": "a part whose archive also has the current task's sidecar"}
    part = legacy.member(obs._json_bytes(message))
    digest = part["sha256"]
    pack, sidecar = legacy.write_pack(root, task, 1, [part])
    indexed = layout.endswith("indexed")
    if indexed:
        legacy.index(root, pack, sidecar)
    if layout == "warm-indexed":
        _blob(child, part["data"])  # this twin lets packed hints warm, but cannot prove placement
    view = tokenize({"messages": [message]}, obs._json_bytes)
    body, size = view.whole_digest()
    part_name, skeleton_name = obs.call_body_name(digest, "json"), obs.call_body_name(body, "json", shared=True)
    obs._store_bodies(root, task, {skeleton_name: view.skeleton})
    ref = obs._blob_ref(root, body, "json", size, task, shared=True)
    state = {"promoted_ref_count": 0}
    walk = source_retention.RetentionWalk(root, child, state)
    reads, probes, writes = count_packed_reads(monkeypatch), [], []
    blob_bytes, put = packs.blob_bytes, tss.put_sources

    def probe(where, given, **kwargs):
        if where == root and given.get("sha256") == digest and kwargs.get("_part") == "carry":
            probes.append(kwargs.get("_allow_own", True))
        return blob_bytes(where, given, **kwargs)

    def put_part(where, owner, rows, **kwargs):
        if where == root and any(row["path"] == part_name for row in rows):
            writes.append(owner)
            if indexed or layout == "own-only-refused":
                raise OSError(errno.ENOSPC, "fixture: refused to write the part")
        return put(where, owner, rows, **kwargs)

    monkeypatch.setattr(packs, "blob_bytes", probe)
    monkeypatch.setattr(tss, "put_sources", put_part)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        if layout == "warm-indexed":
            _read_part_hints(root, task, [digest])
            assert reads == {(pack.name, 0): 1}
        if layout == "own-only-refused":
            with pytest.raises(OSError, match="refused to write the part"):
                walk._carry_parts(view.skeleton, task, rows=True)
        else:
            assert walk._carry_parts(view.skeleton, task, rows=True) == (0 if indexed else 1)
    assert reads == {(pack.name, 0): 1}
    assert (probes, writes) == (([False], []) if indexed else ([False, True], [task]))
    assert not (root / "observability" / "blobs" / f"{part_name}.gz").exists()
    if indexed:
        assert walk.parent_proven[(digest, "json", "")] == (None, True)
    if layout == "own-only-refused":
        with pytest.raises(packs.EvidenceUnavailable):
            obs.container_blob_bytes(root, ref)
    else:
        assert obs.container_blob_bytes(root, ref) == view.whole()


def test_container_carry_proves_taskless_reach_when_its_first_hit_is_a_nested_view(root, monkeypatch):
    from ouroboros import task_source_store as tss

    task = "nested-carry"
    child = headless.prepare_task_drive(root, task, "empty")
    nested = {"messages": [{"content": "nested part"}]}
    nested_ref = obs.write_shared_blob(root, nested, {}, task_id=task)
    stock = legacy.member(obs._json_bytes(nested))
    pack, sidecar = legacy.write_pack(root, task, 1, [stock])
    legacy.index(root, pack, sidecar)
    outer = tokenize({"messages": [nested]}, obs._json_bytes)
    digest, = token_digests(outer.skeleton)
    assert digest == nested_ref["sha256"] == stock["sha256"]
    path = tss.call_container_path(root, task)
    direct = obs.call_body_name(digest, "json")
    assert tss.get_source_info(root, task, direct + ".shared", container_path=path)
    assert tss.get_source_info(root, task, direct, container_path=path) is None
    walk = source_retention.RetentionWalk(root, child, {"promoted_ref_count": 0})
    reads = count_packed_reads(monkeypatch)
    assert walk._carry_parts(outer.skeleton, task, rows=True) == 0
    assert walk.parent_proven[(digest, "json", "")] == (None, True)
    assert reads == {(pack.name, 0): 1}
    assert tss.get_source_info(root, task, direct, container_path=path) is None


@pytest.mark.parametrize("sqlite_splice", [False, True])
def test_next_drain_preserves_the_forward_sweep_from_the_actual_decoder_cursor(root, monkeypatch, sqlite_splice):
    task = "between-sweeps"
    child = headless.prepare_task_drive(root, task, "empty")
    messages = [{"content": str(n) * ((384 << 10) + n)} for n in range(4)]
    parts = [legacy.member(obs._json_bytes(message)) for message in messages]
    pack, sidecar = legacy.write_pack(root, "earlier", 1, parts)
    legacy.index(root, pack, sidecar)
    assert not sidecar.get("xz_frames")
    offsets = [row["offset"] for row in sidecar["members"]]
    assert [row["sha256"] for row in sidecar["members"]] == [part["sha256"] for part in parts]
    refs = [obs._blob_ref(root, part["sha256"], "json", part["size"], task) for part in parts[:3]]
    payload = {"messages": [messages[3]]}
    ref = obs.write_shared_blob(root, payload, {parts[3]["sha256"]: parts[3]}, task_id=task)
    reads, decoding = count_packed_reads(monkeypatch), count_decoding(monkeypatch)
    state = {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}
    with source_retention.retention_walk(root, child, state) as walk:
        walk.reference(refs[1], task, "call_request")  # B sets the scheduler's frontier
        if sqlite_splice:
            walk.reference(ref, task, "call_request")  # D is decoded inside the SQLite splice, outside the sweep
        walk.drain()
        walk.reference(refs[0], task, "call_request")
        walk.reference(refs[2], task, "call_request")
        walk.drain()
    _proven(state)
    order = (1, 3, 0, 2) if sqlite_splice else (1, 2, 0)
    assert list(reads.items()) == [((pack.name, offsets[n]), 1) for n in order], reads
    assert decoding["starts"] == 2, decoding  # unconditionally clearing the frontier also fails the order control
    for part, part_ref in zip(parts, refs):
        assert packs.blob_bytes(root, part_ref) == part["data"]
    assert obs.container_blob_bytes(root, ref) == obs._json_bytes(payload)


def test_plain_parent_whole_does_not_warm_the_producers_skeleton(root, monkeypatch):
    messages, parts, _ = _legacy_parent_parts(root)
    task = "plain-parent"
    child = headless.prepare_task_drive(root, task, "empty")
    ref, whole = _seed_legacy_view(root, child, messages, 0)
    packs.shared_placement_path(root, ref["sha256"]).unlink()
    _blob(root, whole)
    for part in parts:
        _blob(child, part["data"])

    reads = count_packed_reads(monkeypatch)
    state = {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}
    with source_retention.retention_walk(root, child, state) as walk:
        walk.reference(ref, task, "call_request")
        walk.drain()
    _proven(state)
    assert not reads, reads
    assert packs.blob_bytes(root, {**ref, "path": ""}, task_id=task) == whole


@pytest.mark.parametrize("change", ["no_child", "bad_child", "linked_child", "changed_pack", "missing_pack",
                                    "new_generation", "new_scope", "other_task"])
def test_parent_packed_witness_never_hides_a_changed_or_unproved_source(root, tmp_path, monkeypatch, change):
    task = "read-proof"
    child = headless.prepare_task_drive(root, task, "empty")
    part = legacy.member(b'{"value":1}')
    pack, sidecar = legacy.write_pack(root, "older", 1, [part])
    legacy.index(root, pack, sidecar)
    loose = pathlib.Path(_blob(child, part["data"])["path"])
    ref = {"sha256": part["sha256"], "kind": "json", "encoding": "gzip", "size": part["size"]}
    replay = PackedPartReplay(root, child)
    reads = count_packed_reads(monkeypatch)
    if change == "missing_pack":
        pack.unlink()  # indexed, but was never verified; the duplicate can never prove the parent
    else:
        with packs.part_cache_scope(packed_only=True, replay=replay):
            assert packs.blob_bytes(root, ref, task_id=task, _part="record") == part["data"]
        if change == "no_child":
            loose.unlink()
        elif change == "bad_child":
            loose.write_bytes(gzip.compress(b'{"value":2}'))  # right length, wrong digest
        elif change == "linked_child":
            other = tmp_path / "elsewhere.gz"
            loose.rename(other)
            try:
                loose.symlink_to(other)
            except OSError:
                pytest.skip("file links are not available for this user")
        elif change == "changed_pack":
            release_pack_readers(root)
            pack.write_bytes(b"bad XZ")  # same logical generation and index, different file identity
        elif change == "new_generation":
            release_pack_readers(root)
            pack.unlink()
            new, sidecar = legacy.write_pack(root, "older", 2, [part])
            legacy.index(root, new, sidecar)
        elif change == "new_scope":
            replay = PackedPartReplay(root, child)
    addressed_task = "another" if change == "other_task" else task
    before = sum(reads.values())
    with packs.part_cache_scope(packed_only=True, replay=replay):
        if change in {"changed_pack", "missing_pack"}:
            with pytest.raises((packs.EvidenceCorrupt, FileNotFoundError)):
                packs.blob_bytes(root, ref, task_id=addressed_task, _part="check")
        else:
            assert packs.blob_bytes(root, ref, task_id=addressed_task, _part="check") == part["data"]
    assert sum(reads.values()) > before  # the asserted result (or error) came from the actual parent reader


def _read_part_hints(root, task, digests):
    hints = packs.packed_part_hints(root, task, digests, check_open=lambda: None)
    for _, warm in sorted(hints, key=lambda pair: pair[0]):
        warm()


def test_container_hits_skip_the_loose_tree_for_demand_and_every_order_hint(root, monkeypatch):
    from ouroboros import task_source_store as tss

    task = "container-first"
    child = headless.prepare_task_drive(root, task, "empty")
    (child / "observability" / "blobs").mkdir(parents=True, exist_ok=True)
    whole = {"messages": [{"role": "user", "content": "one exact part"}]}
    parts = {}
    ref = obs.write_shared_blob(root, whole, parts, task_id=task)
    (digest,) = parts
    direct = obs.write_blob(root, {"direct": True}, task_id=task)
    loose_dirs = {candidate / "observability" / "blobs" for candidate in (root, child, child.resolve())}

    def guarded(op):
        def check(path, *args, **kwargs):
            assert not any(pathlib.Path(path).is_relative_to(directory) for directory in loose_dirs), (op, path)
            return op(path, *args, **kwargs)
        return check

    with monkeypatch.context() as paths:
        for name in ("stat", "lstat", "resolve", "open"):
            paths.setattr(pathlib.Path, name, guarded(getattr(pathlib.Path, name)))
        paths.setattr(packs, "read_loose_gzip", guarded(packs.read_loose_gzip))
        paths.setattr(gzip, "open", guarded(gzip.open))
        replay = PackedPartReplay(root, child)
        with packs.part_cache_scope(packed_only=True, replay=replay):
            assert packs.read_position(root, sha256=ref["sha256"], kind="json", task_id=task) == ()
            assert not list(packs.packed_part_hints(root, task, parts, check_open=lambda: None))
            hints = evidence_part_cache.LooseViewHintBatch(replay, {ref["sha256"], direct["sha256"]})
            assert hints.skeleton(ref["sha256"], 2048) is None
            assert hints.skeleton(direct["sha256"], 2048) == b""
            witness, part_witness = [], []
            raw = packs.blob_bytes(root, ref, _source_out=witness)
            assert json.loads(raw) == whole
            assert json.loads(packs.blob_bytes(root, parts[digest], _part="check", _source_out=part_witness)) == whole["messages"][0]
            container = tss.call_container_path(root, task)
            assert witness == [(root, container, tokenize(whole, obs._json_bytes).skeleton, False)]
            assert part_witness == [(root, container, None, False)]


@pytest.mark.parametrize("unanswered", [False, True], ids=["ready", "unanswered"])
def test_retention_batches_container_order_hints_beside_older_packs(root, monkeypatch, unanswered):
    from ouroboros import task_source_store as tss

    task = "batch-order"
    child = headless.prepare_task_drive(root, task, "empty")
    packs.packs_dir(root).mkdir(parents=True, exist_ok=True)
    refs = [obs.write_blob(root, {"result": n}, task_id=task) for n in range(9)]
    container = tss.call_container_path(root, task)
    attempts, opened, connect = [], [], tss._connect

    def count(path, *args, **kwargs):
        if path == container and kwargs.get("passive"):
            attempts.append(path)
            if unanswered:
                return None  # an existing container could not answer; the real read must still try it
            result = connect(path, *args, **kwargs)
            if result is not None:
                opened.append(path)
            return result
        return connect(path, *args, **kwargs)

    monkeypatch.setattr(tss, "_connect", count)
    _drain_views(root, child, task, refs)
    assert attempts == [container, container]  # one ordering batch and one subsequent loose-view hint batch
    assert opened == ([] if unanswered else attempts)
    assert [obs.container_blob_bytes(root, ref) for ref in refs] == [obs._json_bytes({"result": n}) for n in range(9)]


@pytest.mark.parametrize("metadata", ["ready", "unanswered", "no-archive"])
def test_inventory_keeps_exact_parts_with_interleaved_order_hints(root, monkeypatch, metadata):
    from ouroboros import task_source_store as tss

    task = "interleaved-inventory"
    child = headless.prepare_task_drive(root, task, "empty")
    if metadata != "no-archive":
        legacy.index(root, *legacy.write_pack(root, "older", 1, [legacy.member(b'{"older":true}')]))
    obs.write_blob(root, {"existing": "parent call container"}, task_id=task)
    refs = []
    for n in range(9):
        payload, parts = {"messages": [{"content": f"one new message part {n}"}]}, {}
        ref = obs.write_shared_blob(child, payload, parts, task_id=task)
        [part] = parts.values()
        obs.write_call_manifest(child, task_id=task, call_id=f"view-{n:02}", manifest={
            "call_type": "llm_request", "full_payload_ref": ref, "shared_parts": [part],
        })
        refs.append((ref, obs._json_bytes(payload)))

    paths = {tss.call_container_path(place, task) for place in (root, child)}
    attempted, order_attempted, order_opened = set(), [], []
    in_position, position, connect = False, packs.read_position, tss._connect

    def order_probe(*args, **kwargs):
        nonlocal in_position
        in_position = True
        try:
            return position(*args, **kwargs)
        finally:
            in_position = False

    def count(path, *args, **kwargs):
        passive = path in paths and kwargs.get("passive")
        if passive:
            attempted.add(path)
            if in_position:
                order_attempted.append(path)
            if metadata == "unanswered":
                return None  # the exact demand read remains available
        conn = connect(path, *args, **kwargs)
        if passive and in_position and conn is not None:
            order_opened.append(path)
        return conn

    monkeypatch.setattr(packs, "read_position", order_probe)
    monkeypatch.setattr(tss, "_connect", count)
    state = _walk(root, child, task)
    _proven(state)
    assert state["call_inventory_preserved"]
    expected = sorted(paths) if metadata != "no-archive" else []
    assert attempted == set(expected)
    assert sorted(order_attempted) == expected  # no second SQLite open for the following skeletons
    assert sorted(order_opened) == (expected if metadata == "ready" else [])
    remove_store_tree(child)
    assert [obs.container_blob_bytes(root, ref) for ref, _ in refs] == [raw for _, raw in refs]


def test_a_cached_private_container_part_cannot_answer_a_taskless_splice(root):
    raw = b'{"authorship":"private"}'
    own = obs.write_blob_bytes(root, raw, task_id="private-parts")
    digest = own["sha256"]
    with packs.part_cache_scope():
        assert packs.shared_part_reader(root, task_id="private-parts")(digest) == raw
        with pytest.raises(FileNotFoundError):
            packs.shared_part_reader(root, task_id="private-parts", inside_container=True)(digest)
        with pytest.raises(FileNotFoundError):
            packs.shared_part_reader(root, task_id="other-task")(digest)


def test_part_hint_leaves_a_legacy_wal_container_to_demand(root, monkeypatch):
    import contextlib
    import sqlite3

    from ouroboros import store
    from ouroboros import task_source_store as tss

    task = "wal-hint"
    child = headless.prepare_task_drive(root, task, "empty")
    part = legacy.member(b'{"value":1}')
    _blob(child, part["data"])
    pack, sidecar = legacy.write_pack(root, "older", 1, [part])
    legacy.index(root, pack, sidecar)
    ref = obs.write_blob_bytes(root, part["data"], task_id=task)
    container = tss.call_container_path(root, task)
    with contextlib.closing(sqlite3.connect(container)) as conn:
        assert conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
    assert store.wal_file(container)

    reads = count_packed_reads(monkeypatch)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        assert packs.read_position(root, sha256=part["sha256"], kind="json", task_id=task) is None
        batch = evidence_part_cache.LooseViewHintBatch(PackedPartReplay(root, child), {part["sha256"]})
        assert batch.skeleton(part["sha256"], 2048) is None
        _read_part_hints(root, task, {part["sha256"]})
        assert store.wal_file(container) and not reads
        assert packs.blob_bytes(root, {**ref, "path": ""}, task_id=task, _part="check") == part["data"]
    assert not reads


def test_optional_index_hint_never_enrolls_repair_or_overrides_the_real_reader(root):
    task = "hint-index"
    child = headless.prepare_task_drive(root, task, "empty")
    part = legacy.member(b'{"value":1}')
    _blob(child, part["data"])
    pack, _ = legacy.write_pack(root, "older", 1, [part])
    damaged = packs.packs_dir(root) / packs.INDEX_NAME
    mark = packs.packs_dir(root) / packs.DAMAGED_MARK
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        _read_part_hints(root, task, {part["sha256"]})
        assert not damaged.exists() and not mark.exists()
        damaged.write_bytes(b"not an index")
        _read_part_hints(root, task, {part["sha256"]})
        assert not mark.exists() and damaged.read_bytes() == b"not an index"
        with pytest.raises(packs.EvidenceUnavailable):
            packs.blob_bytes(root, {**part, "encoding": "gzip"}, task_id=task, _part="check")
    assert pack.exists() and mark.exists()  # the true read, unlike a hint, still owes its normal repair


def test_one_failed_pack_prefix_stops_only_its_speculative_reads(root, monkeypatch):
    task = "hint-damaged-pack"
    child = headless.prepare_task_drive(root, task, "empty")
    broken = [legacy.member(f'{{"broken":{n}}}'.encode()) for n in range(3)]
    healthy = legacy.member(b'{"healthy":true}')
    for part in [*broken, healthy]:
        _blob(child, part["data"])
    bad_pack, first = legacy.write_pack(root, "a-broken", 1, broken)
    good_pack, second = legacy.write_pack(root, "z-good", 1, [healthy, broken[0]])
    legacy.index(root, bad_pack, first)
    legacy.index(root, good_pack, second)
    bad_pack.write_bytes(b"not XZ")  # The published placement stays selected, but its prefix won't decode.
    reads = count_packed_reads(monkeypatch)
    with packs.part_cache_scope(packed_only=True, replay=PackedPartReplay(root, child)):
        _read_part_hints(root, task, {part["sha256"] for part in [*broken, healthy]})
        assert sum(n for (name, _), n in reads.items() if name == bad_pack.name) == 1
        assert sum(n for (name, _), n in reads.items() if name == good_pack.name) == 1
        # Demand must try the selected pack again, fail visibly if no other copy exists, and otherwise use the next.
        for part in broken[:2]:
            ref = {key: part[key] for key in ("sha256", "kind", "size")} | {"encoding": "gzip"}
            if part is broken[0]:
                assert packs.blob_bytes(root, ref, task_id=task, _part="check") == part["data"]
            else:
                with pytest.raises(packs.EvidenceCorrupt):
                    packs.blob_bytes(root, ref, task_id=task, _part="check")
        assert sum(n for (name, _), n in reads.items() if name == bad_pack.name) == 3
