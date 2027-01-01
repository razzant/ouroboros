"""The compact state contract and the read-only addresses a client asks it to resolve."""
from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import project_admission, store, store_bindings, task_results, task_store
from ouroboros.gateway import state_addresses, work_projection as wp
from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.state_addresses import placement_revision
from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS, binding_sha
from ouroboros.store_import import OCCUPIED
from tests._bindings import break_bindings, save_bindings
from tests._client_contract import BY_TOKEN, DOCUMENT, assert_bound
from tests._queue_state import gateway, read_state  # noqa: F401
from tests._store_shared import independent_writer, seed_result, unavailable_store

PATH = "/api/state/resolve"
MAX_SAFE_CHAT = (1 << 53) - 1


@pytest.fixture
def client(tmp_path):
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as active:
        yield active


def resolve(client, status=200, **body):
    response = client.post(PATH, json=body)
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    assert assert_bound("POST " + PATH, response) == ("StateResolveResponse" if status == 200 else "ErrorResponse")
    return response.json()


def _continue_edge(predecessor: str, successor: str, *, state: str = "admitted"):
    binding = {"verb": "continue", "predecessor_task_id": predecessor, "successor_task_id": successor}
    receipt = {"binding": binding, "binding_sha256": binding_sha(binding)}
    return {"state": state, "successor_task_id": successor, **receipt}, receipt


def _occupied_reads(monkeypatch):
    """Record the enclosing snapshot once per actual quarantine SELECT, even for an absent key."""
    reads, transaction = [], store.transaction

    @contextlib.contextmanager
    def traced(conn, **kwargs):
        with transaction(conn, **kwargs):
            if kwargs["write"]:
                yield conn
                return
            statements = []
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)
        reads.extend(statements for sql in statements if "from meta" in sql.lower() and f"'{OCCUPIED}'" in sql)

    monkeypatch.setattr(store, "transaction", traced)
    return reads


def test_compact_is_a_separate_shape_and_keeps_the_other_fields():
    state = BY_TOKEN["GET /api/state"]
    assert set(state["query"]) == {"bindings_since", "view"}
    assert state["responses"]["200"]["schemas"] == ["StateResponse", "CompactStateResponse"]
    schemas = DOCUMENT["schemas"]
    full, compact = schemas["StateResponse"], schemas["CompactStateResponse"]
    omitted = {"project_chat_ids", "task_bindings", "task_bindings_revision", "task_bindings_unchanged"}
    assert omitted <= set(full["required"])
    assert set(compact["required"]) == (set(full["required"]) - omitted) | {"view", "placement_revision"}
    assert compact["properties"] == {
        **{key: spec for key, spec in full["properties"].items() if key not in omitted},
        "view": {"enum": ["compact"]},
        "placement_revision": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    }
    assert schemas["StateResolveResponse"]["required"] == ["chats", "placement_revision", "tasks"]
    assert schemas["StateTaskAddress"]["required"] == ["binding", "latest_task_id"]
    assert schemas["StateTaskAddress"]["properties"]["next_task_id"] == {"type": "string"}


def test_bound_before_task_unbound_unknown_and_tombstone_are_distinct(client, tmp_path, monkeypatch):
    client.app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: "0123456789abcdef")
    binding = {"project_id": "rose", "project_chat_id": 12, "source_text": "private opening"}
    save_bindings(tmp_path, {"bindings": {"early": binding, "broken": None, "bad": dict(binding, project_chat_id=True),
                                         "elsewhere": binding}})
    seed_result(tmp_path, "plain", {"status": "completed", "project_id": "rose", "chat_id": 12})
    path = tmp_path / "state/projects.json"
    path.write_text(json.dumps({"projects": [{"id": "rose", "chat_id": 12},
                                             {"id": "old", "chat_id": 13, "lifecycle": "tombstoned"}]}))
    scope = client.get("/api/projects?id=missing").json()["profile_scope"]
    assert scope == "0123456789abcdef"
    reads, read = [], project_admission.by_chats

    def reservations(root, ids):
        reads.append(set(ids))
        return read(root, ids)

    monkeypatch.setattr(project_admission, "by_chats", reservations)
    revision = placement_revision(tmp_path)
    assert revision
    assert resolve(client, task_ids=["early", "broken", "bad", "plain", "missing"], chat_ids=[12, 13, 14, 0]) == {
        "profile_scope": scope, "placement_revision": revision,
        "tasks": {
            "early": {"binding": {"project_id": "rose", "chat_id": 12}, "latest_task_id": None},
            "plain": {"binding": None, "latest_task_id": "plain"},
            "missing": {"binding": None, "latest_task_id": None},
            "broken": None, "bad": None,
        },
        "chats": {"12": True, "13": True, "14": False, "0": False},
    }
    seed_result(tmp_path, "unrelated", {"status": "running"})
    assert resolve(client, chat_ids=[0, 14, 13, 12])["chats"]["13"] is True
    assert reads == [{0, 12, 13, 14}]
    revision = placement_revision(tmp_path)
    path.write_text('{"projects":[]}')
    assert placement_revision(tmp_path) != revision
    assert resolve(client, chat_ids=[0, 14, 13, 12])["chats"]["13"] is False
    break_bindings(tmp_path)
    resolve(client, 503, task_ids=["early"])


def test_continue_without_a_binding_write_changes_the_revision_and_only_rereads_changed_links(
        client, tmp_path, monkeypatch):
    binding = {"verb": "continue", "predecessor_task_id": "p", "successor_task_id": "s"}
    receipt = {"binding": binding, "binding_sha256": binding_sha(binding)}
    claim = {"state": "bound", "successor_task_id": "s", **receipt}
    seed_result(tmp_path, "p", {"status": "cancelled", "continued_by": claim, "result": "large" * 20000})
    seed_result(tmp_path, "s", {"status": "scheduled", "continuation_admission": receipt})
    seq = store_bindings.revision(tmp_path)
    reads, records = [], task_store.episode_documents

    def narrow(root, ids):
        rows = records(root, ids)
        reads.extend(rows)
        assert all("result" not in row for row in rows.values())
        return rows

    monkeypatch.setattr(task_store, "episode_documents", narrow)
    first = resolve(client, task_ids=["p"])
    assert first["tasks"]["p"] == {"binding": None, "latest_task_id": "p"}
    assert reads == ["p", "s"]
    seed_result(tmp_path, "unrelated", {"status": "running"})
    assert resolve(client, task_ids=["p"])["tasks"] == first["tasks"]
    assert reads == ["p", "s"]
    prior = placement_revision(tmp_path)
    seed_result(tmp_path, "s", {"status": "completed", "continuation_admission": receipt})
    second = resolve(client, task_ids=["p"])
    assert second["tasks"]["p"]["latest_task_id"] == "s"
    assert second["tasks"]["p"]["next_task_id"] == "s"
    assert second["placement_revision"] == placement_revision(tmp_path) != prior
    assert reads == ["p", "s", "s"]
    seed_result(tmp_path, "s", {"status": "completed", "continuation_admission": dict(receipt, binding_sha256="wrong")})
    damaged = resolve(client, task_ids=["p"])
    assert damaged["tasks"]["p"] == {"binding": None, "latest_task_id": None}
    assert damaged["placement_revision"] != second["placement_revision"]
    assert store_bindings.revision(tmp_path) == seq
    with store.open_store(tmp_path, write=False) as txn:
        epoch = store_bindings._state(txn)["epoch"]
    cached_sources = {key[0] for key in state_addresses._EPISODES if key[0][0] == str(tmp_path)}
    assert cached_sources and all(len(src) == 4 and src[3] == epoch for src in cached_sources)


def test_opaque_registry_stamp_invalidates_chats_but_only_the_profile_invalidates_episodes(
        client, tmp_path, monkeypatch):
    from ouroboros import projects_registry as registry

    seed_result(tmp_path, "p", {"status": "completed"})
    path = tmp_path / "state/projects.json"
    path.write_text('{"projects":[]}')
    generation = 10
    monkeypatch.setattr(registry, "_reply_registry_identity", lambda root: generation)
    monkeypatch.setattr(registry, "registry_profile", lambda stamp: stamp // 10, raising=False)
    monkeypatch.setattr(registry, "registry_reusable", lambda stamp: True, raising=False)
    reads, load = [], task_store.episode_documents

    def episodes(root, ids):
        reads.append(set(ids))
        return load(root, ids)

    monkeypatch.setattr(task_store, "episode_documents", episodes)
    first = resolve(client, task_ids=["p"], chat_ids=[12])
    assert first["chats"] == {"12": False} and first["tasks"]["p"]["latest_task_id"] == "p"
    path.write_text('{"projects":[{"id":"rose","chat_id":12}]}')
    generation = 11
    moved = resolve(client, task_ids=["p"], chat_ids=[12])
    assert moved["placement_revision"] != first["placement_revision"] and moved["chats"] == {"12": True}
    assert reads == [{"p"}]
    generation = 20
    assert resolve(client, task_ids=["p"])["tasks"] == first["tasks"]
    assert reads == [{"p"}, {"p"}]


def test_first_use_chat_miss_expires_when_only_dialogue_changes(client, tmp_path):
    from ouroboros import dialogue_store

    seed_result(tmp_path, "p", {"status": "completed"})
    first = resolve(client, chat_ids=[12])
    assert first["chats"] == {"12": False} and first["placement_revision"] is None
    dialogue_store.append(tmp_path, "chat", {
        "type": "project_started", "chat_id": 1, "project_id": "rose",
        "role": "system", "direction": "out", "text": "Saved notice",
    })
    resolve(client, 503, chat_ids=[12])
    partial = resolve(client, task_ids=["p"], chat_ids=[12])
    assert partial["chats"] == {"12": None} and partial["placement_revision"] is None
    assert partial["tasks"]["p"]["latest_task_id"] == "p"


def test_missed_continues_report_the_first_link_only_on_a_proven_path(client, tmp_path):
    ab, entry_b = _continue_edge("a", "b", state="bound")
    bc, entry_c = _continue_edge("b", "c")
    seed_result(tmp_path, "a", {"status": "cancelled", "continued_by": ab})
    seed_result(tmp_path, "b", {"status": "completed", "continuation_admission": entry_b, "continued_by": bc})
    seed_result(tmp_path, "c", {"status": "completed", "continuation_admission": entry_c})
    assert resolve(client, task_ids=["a", "b", "c"])["tasks"] == {
        "a": {"binding": None, "next_task_id": "b", "latest_task_id": "c"},
        "b": {"binding": None, "next_task_id": "c", "latest_task_id": "c"},
        "c": {"binding": None, "latest_task_id": "c"},
    }
    seed_result(tmp_path, "c", {"status": "completed", "continuation_admission": entry_b})
    assert resolve(client, task_ids=["a"])["tasks"]["a"] == {"binding": None, "latest_task_id": None}


@pytest.mark.parametrize("legacy", [False, True])
def test_unindexed_terminal_successor_matches_projection(client, tmp_path, monkeypatch, legacy):
    from ouroboros.gateway.work_projection import _Observations, _latest_episode

    claim, receipt = _continue_edge("p", "s", state="bound")
    if legacy:
        del claim["state"]
    seed_result(tmp_path, "p", {"status": "cancelled", "continued_by": claim})
    seed_result(tmp_path, "s", {"status": "completed", "continuation_admission": receipt})
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("DELETE FROM tasks WHERE task_id='s'")
    assert _latest_episode("p", _Observations(tmp_path)) == ("s", False)
    reads = _occupied_reads(monkeypatch)
    assert resolve(client, task_ids=["p", "s"])["tasks"] == {
        "p": {"binding": None, "next_task_id": "s", "latest_task_id": "s"},
        "s": {"binding": None, "latest_task_id": "s"},
    }
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("UPDATE task_bodies SET body='{bad' WHERE task_id='s'")
    assert resolve(client, task_ids=["p"])["tasks"]["p"] == {"binding": None, "latest_task_id": None}
    assert not reads


def test_unindexed_body_arrival_and_churn_only_invalidate_dependent_chains(client, tmp_path, monkeypatch):
    claim, receipt = _continue_edge("p", "s", state="bound")
    seed_result(tmp_path, "p", {"status": "cancelled", "continued_by": claim})
    seed_result(tmp_path, "ok", {"status": "completed"})
    reads = _occupied_reads(monkeypatch)
    walk = state_addresses._episode_proofs
    status = "scheduled"

    def change_after_walk(*args):
        nonlocal status
        proofs = walk(*args)
        status = "completed" if status == "scheduled" else "scheduled"
        body = {"task_id": "s", "status": status, "continuation_admission": receipt}
        with independent_writer(store.store_path(tmp_path)) as conn:
            conn.execute("INSERT OR REPLACE INTO task_bodies(task_id, body) VALUES ('s', ?)", (json.dumps(body),))
        return proofs

    monkeypatch.setattr(state_addresses, "_episode_proofs", change_after_walk)
    result = resolve(client, task_ids=["p", "ok"])
    assert result["placement_revision"] is None
    assert result["tasks"] == {
        "p": {"binding": None, "latest_task_id": None},
        "ok": {"binding": None, "latest_task_id": "ok"},
    }
    assert not reads


def _damage_binding(tmp_path, tid, field):
    with independent_writer(store.store_path(tmp_path)) as conn:
        body = json.loads(conn.execute("SELECT body FROM task_bodies WHERE task_id=?", (tid,)).fetchone()[0])
        body[field]["binding"]["extra"] = "\ud800"
        conn.execute("UPDATE task_bodies SET body=? WHERE task_id=?", (json.dumps(body), tid))


def test_an_unencodable_claim_leaves_only_its_own_outcome_unknown(client, tmp_path, monkeypatch):
    claim, _ = _continue_edge("damaged", "next")
    seed_result(tmp_path, "damaged", {"status": "cancelled", "continued_by": claim})
    seed_result(tmp_path, "ok", {"status": "completed"})
    _damage_binding(tmp_path, "damaged", "continued_by")
    reads = _occupied_reads(monkeypatch)
    assert resolve(client, task_ids=["damaged", "ok"])["tasks"] == {
        "damaged": {"binding": None, "latest_task_id": None},
        "ok": {"binding": None, "latest_task_id": "ok"},
    }
    assert not reads


def test_broken_links_and_a_claim_beyond_a_prepared_episode_never_read_quarantine(client, tmp_path, monkeypatch):
    lost, _ = _continue_edge("lost", "missing")
    bad, _ = _continue_edge("bad", "absent", state="bound")
    foreign, _ = _continue_edge("another", "absent", state="bound")
    blank, _ = _continue_edge("blank", "absent", state="")
    mismatch, _ = _continue_edge("mismatch", "expected", state="bound")
    mismatch["successor_task_id"] = "other"
    prepared, receipt = _continue_edge("prior", "staged", state="bound")
    later, _ = _continue_edge("staged", "later", state="bound")
    cycle, own = _continue_edge("cycle", "cycle")
    seed_result(tmp_path, "lost", {"status": "cancelled", "continued_by": lost})
    seed_result(tmp_path, "bad", {"status": "cancelled", "continued_by": dict(bad, binding_sha256="broken")})
    seed_result(tmp_path, "foreign", {"status": "cancelled", "continued_by": foreign})
    seed_result(tmp_path, "blank", {"status": "cancelled", "continued_by": blank})
    seed_result(tmp_path, "mismatch", {"status": "cancelled", "continued_by": mismatch})
    seed_result(tmp_path, "other", {"status": "completed"})
    seed_result(tmp_path, "prior", {"status": "failed", "continued_by": prepared})
    seed_result(tmp_path, "staged", {"status": "scheduled", "continuation_admission": receipt, "continued_by": later})
    seed_result(tmp_path, "cycle", {"status": "completed", "continued_by": cycle, "continuation_admission": own})
    reads = _occupied_reads(monkeypatch)
    fetched, documents = set(), task_store.episode_documents

    def tracked(root, ids):
        fetched.update(ids)
        return documents(root, ids)

    monkeypatch.setattr(task_store, "episode_documents", tracked)
    gaps = ["lost", "bad", "foreign", "blank", "mismatch", "cycle", "missing"]
    assert resolve(client, task_ids=[*gaps, "prior"])["tasks"] == {
        **{tid: {"binding": None, "latest_task_id": None} for tid in gaps},
        "prior": {"binding": None, "latest_task_id": "prior"},
    }
    assert "staged" in fetched and "other" not in fetched
    assert not reads


@pytest.mark.parametrize("unindexed", [False, True])
@pytest.mark.parametrize("empty,metric", [({}, 1), (None, 1), (False, 1), (None, float("nan"))])
def test_continue_fields_must_be_absent_to_mean_no_claim_or_no_receipt(
        client, tmp_path, monkeypatch, unindexed, empty, metric):
    from ouroboros import delegate_custody as custody

    advance, receipt = _continue_edge("a", "b")
    broken, _ = _continue_edge("p", "s", state="bound")
    pending, _ = _continue_edge("q", "seed", state="bound")
    rows = {
        "a": {"continued_by": advance},
        "b": {"continuation_admission": receipt, "continued_by": empty},
        "p": {"continued_by": broken},
        "s": {"status": "scheduled", "continuation_admission": empty},
        "q": {"continued_by": pending},
        "seed": {"status": "scheduled"},
    }
    for tid, fields in rows.items():
        seed_result(tmp_path, tid, {"status": "cancelled", "chat_id": 42, "project_id": "rose",
                                    "metric": metric, **fields})
    for tid in ("a", "p", "q"):
        assert custody.emit(tmp_path, custody.STARTED, {"run_id": "run-" + tid, "task_id": tid, "root_task_id": tid})
    if unindexed:
        with independent_writer(store.store_path(tmp_path)) as conn:
            conn.executemany("DELETE FROM tasks WHERE task_id=?", [(tid,) for tid in rows])

    reads = _occupied_reads(monkeypatch)
    gap = {"binding": None, "latest_task_id": None}
    assert resolve(client, task_ids=["a", "b", "p", "q", "seed"])["tasks"] == {
        "a": gap, "b": gap, "p": gap, "q": {"binding": None, "latest_task_id": "q"},
        "seed": {"binding": None, "latest_task_id": "seed"},
    }
    assert not reads
    snap = wp.works_snapshot(tmp_path, [], {})
    works = {w["work_id"]: w for w in snap["works"]}
    assert {w: row["episode"]["task_id"] for w, row in works.items()} == {"a": "b", "p": "p", "q": "q"}
    assert "outcome" not in works["a"] and "outcome" not in works["p"]
    assert works["q"]["outcome"] == "cancelled"
    assert {g["task_id"] for g in snap["works_gaps"] if g["reason"] == "episode_record_unavailable"} == {"b", "s"}
    for tid, work in works.items():
        assert [c["target"] for c in work["controls"] if c["action"] == "stop"] == [tid]


@pytest.mark.parametrize("damage", [{"task_id": "other"}, {"task_id": 42}, {"status": " "}, {"status": []}])
def test_invalid_first_episode_cannot_place_a_held_run_or_override_a_live_stop(client, tmp_path, monkeypatch, damage):
    from ouroboros import delegate_custody as custody

    seed_result(tmp_path, "42", {"status": "completed"})
    assert custody.emit(tmp_path, custody.STARTED, {"run_id": "run", "task_id": "42", "root_task_id": "42"})
    body = {"task_id": "42", "status": "completed", "chat_id": 77, "project_id": "foreign",
            "metadata": {"continuation": {"work_id": "elsewhere"}}, **damage}
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("UPDATE task_bodies SET body=? WHERE task_id='42'", (json.dumps(body),))

    loads, load = [], task_results.load_task_result

    def counted(root, task_id, **kwargs):
        loads.append(task_id)
        return load(root, task_id, **kwargs)

    monkeypatch.setattr(task_results, "load_task_result", counted)
    assert resolve(client, task_ids=["42"])["tasks"]["42"] == {"binding": None, "latest_task_id": None}
    assert not loads
    snap = wp.works_snapshot(tmp_path, [], {})
    assert loads == ["42"]
    assert not snap["works_complete"] and not snap["works"] and not snap["rooms"]
    gap = {"reason": "episode_record_unavailable", "task_id": "42"}
    assert gap in snap["works_gaps"]

    # The live census proves its own address and Stop even when storage cannot.
    live = {"activity_id": "42", "phase": "working", "kind": "managed_task", "chat_id": 1, "live": True}
    [work] = wp.works_snapshot(tmp_path, [live], {})["works"]
    assert (work["work_id"], work["room"], work["confirmed"]) == ("42", 1, False)
    assert work["gaps"] == [gap] and "outcome" not in work
    assert [c["target"] for c in work["controls"] if c["action"] == "stop"] == ["42"]


def test_tail_continue_proves_its_episode_without_changing_stop(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody

    def add(case, status="completed"):
        p, s = "p_" + case, "s_" + case
        claim, receipt = _continue_edge(p, s, state="bound")
        if case == "orphan":
            del claim["state"], claim["binding"]["verb"]
            claim["binding_sha256"] = receipt["binding_sha256"] = binding_sha(claim["binding"])
        seed_result(tmp_path, p, {"status": "cancelled", "chat_id": 42, "project_id": "rose", "continued_by": claim})
        if status:
            seed_result(tmp_path, s, {"status": status, "chat_id": 42, "project_id": "rose",
                                      "continuation_admission": receipt})
        assert custody.emit(tmp_path, custody.STARTED, {"run_id": "run-" + case, "task_id": p, "root_task_id": p})

    for case in ("healthy", "orphan", "missing", "wrong", "blank"):
        add(case)
    add("scheduled", "scheduled")
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(OCCUPIED, {"s_occupied": "quarantined_schema"})
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("DELETE FROM tasks WHERE task_id='s_orphan'")
        conn.execute("DELETE FROM task_bodies WHERE task_id='s_missing'")
        conn.execute("UPDATE task_bodies SET body=json_set(body,'$.task_id','other') WHERE task_id='s_wrong'")
        conn.execute("UPDATE task_bodies SET body=json_set(body,'$.status','') WHERE task_id='s_blank'")

    reads = _occupied_reads(monkeypatch)
    probes, stamps = [], task_store.episode_stamps

    def tracked(root, ids, **kwargs):
        probes.extend(ids)
        return stamps(root, ids, **kwargs)

    monkeypatch.setattr(task_store, "episode_stamps", tracked)
    fresh = {"activity_id": "fresh", "kind": "direct_chat", "phase": "working", "chat_id": 1}
    snap = wp.works_snapshot(tmp_path, [fresh], {})
    assert snap["works"] and not probes
    [hot] = reads
    assert any("t.control_valid" in sql and '"fresh"' in sql for sql in hot)
    add("absent", None)
    add("occupied", None)
    reads.clear()
    snap = wp.works_snapshot(tmp_path, [], {})
    assert not snap["works_complete"]
    assert sorted(probes) == ["s_absent", "s_occupied"]
    [proof] = reads
    assert any("cast(value as blob)" in sql.lower() and f"'{OCCUPIED}'" in sql for sql in proof)
    bad = {"missing", "wrong", "blank", "occupied"}
    assert {g["task_id"] for g in snap["works_gaps"] if g["reason"] == "episode_record_unavailable"} == {"s_" + c for c in bad}
    works = {w["work_id"]: w for w in snap["works"]}
    for case in bad | {"healthy", "orphan", "scheduled", "absent"}:
        p = "p_" + case
        work = works[p]
        moved = case in {"healthy", "orphan"}
        assert work["episode"]["task_id"] == ("s_" + case if moved else p)
        assert work.get("outcome") == (None if case in bad else "completed" if moved else "cancelled")
        assert work["confirmed"] and [c["target"] for c in work["controls"] if c["action"] == "stop"] == [p]

    # A falsey quarantine value of the wrong type cannot prove absence.
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(OCCUPIED, [])
    assert wp._latest_episode("p_absent", wp._Observations(tmp_path)) == ("p_absent", True)


def _ended_trees(tmp_path, first="a", last="z", case="healthy"):
    from ouroboros import delegate_custody as custody

    early, middle = _continue_edge(first, "m")
    late, receipt = _continue_edge("m", last)
    if case == "mismatch":
        receipt = dict(receipt, binding_sha256="wrong")
    start = {"status": "cancelled", "chat_id": 1, "continued_by": early}
    if case == "detached":
        del start["continued_by"]  # The last root still names the work but the forward proof is missing.
    if case == "damaged":
        start["cancel_origin"] = {"request_id": "stop-1"}
    seed_result(tmp_path, first, start)
    seed_result(tmp_path, "m", {
        "status": "cancelled", "chat_id": 1, "continuation_admission": middle, "continued_by": late,
        "metadata": {"continuation": {"work_id": first, "predecessor_task_id": first}},
    })
    seed_result(tmp_path, last, {
        "status": "completed", "chat_id": 1, "continuation_admission": receipt,
        "metadata": {"continuation": {"work_id": first, "predecessor_task_id": "m"}},
    })
    for tid in (first, last):
        assert custody.emit(tmp_path, custody.STARTED, {"run_id": "run-" + tid, "task_id": tid, "root_task_id": tid})
    if case in {"missing", "damaged"}:
        with independent_writer(store.store_path(tmp_path)) as conn:
            if case == "missing":
                conn.execute("DELETE FROM task_bodies WHERE task_id='m'")
            else:
                conn.execute("UPDATE task_bodies SET body='{bad' WHERE task_id='m'")


@pytest.mark.parametrize("first,last", [("a", "z"), ("z", "a")])
@pytest.mark.parametrize("case", ["healthy", "missing", "damaged", "mismatch", "detached"])
def test_ended_work_with_two_trees_follows_continue_in_either_id_order(client, tmp_path, first, last, case):
    _ended_trees(tmp_path, first, last, case)
    snap = wp.works_snapshot(tmp_path, [], {}, bindings=wp.WorkBindings(tmp_path))
    [work] = snap["works"]
    tasks = resolve(client, task_ids=[first, last])["tasks"]
    assert (work["work_id"], work["room"]) == (first, 1)
    assert sorted(c["target"] for c in work["controls"] if c["action"] == "stop") == ["a", "z"]
    assert tasks[last]["latest_task_id"] == last
    pauses = [c["target"] for c in work["controls"] if c["action"] == "pause"]
    if case == "healthy":
        assert tasks[first]["latest_task_id"] == work["episode"]["task_id"] == last
        assert work["outcome"] == "completed"
        assert pauses == [last]
    else:
        assert tasks[first]["latest_task_id"] == (first if case == "detached" else None)
        assert work["episode"]["task_id"] == ("m" if case == "mismatch" else first)
        assert "outcome" not in work
        assert not any(c["action"] == "stop_earlier" for c in work["controls"])
        assert pauses == ([last] if case == "damaged" else [])
        missing = last if case in {"mismatch", "detached"} else "m"
        assert {"reason": "episode_record_unavailable", "task_id": missing} in snap["works_gaps"]


def test_an_unencodable_claim_keeps_both_tree_stops_and_a_live_neighbor(gateway):  # noqa: F811
    from ouroboros.gateway.tasks import _record_stop

    _ended_trees(gateway.root)
    _damage_binding(gateway.root, "a", "continued_by")
    seed_result(gateway.root, "own", {"status": "running", "chat_id": 1})
    gateway.running["own"] = {"attempt": 1, "task": {"id": "own", "chat_id": 1}}
    body = read_state(gateway)
    works = {w["work_id"]: w for w in body["works"]}
    assert set(works) == {"a", "own"} and works["own"]["confirmed"]
    assert not body["works_complete"]
    assert body["works_gaps"] == [{"reason": "episode_record_unavailable", "task_id": "a"}]
    work = works["a"]
    assert work["episode"] == {"task_id": "a", "live": False} and "outcome" not in work
    assert not work["convertible_to_project"]
    assert work["controls"] == [{"action": "stop", "target": tid, "scope": "cascade"} for tid in ("a", "z")]
    assert _record_stop("m", cascade=True, stop_action_id="stop-m") is None
    for control in work["controls"]:
        tid = control["target"]
        assert _record_stop(tid, cascade=True, stop_action_id="stop-" + tid)["task_id"] == tid


@pytest.mark.parametrize("tid,field", [("m", "continued_by"), ("z", "continuation_admission")])
def test_an_unencodable_edge_cannot_join_stops_across_a_damaged_origin(tmp_path, tid, field):
    _ended_trees(tmp_path)
    _damage_binding(tmp_path, tid, field)
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("DELETE FROM task_bodies WHERE task_id='a'")
    live = {"activity_id": "z", "phase": "working", "kind": "managed_task", "chat_id": 1}
    snap = wp.works_snapshot(tmp_path, [live], {})
    [work] = snap["works"]
    assert not snap["works_complete"] and not work["confirmed"] and work["work_id"] == "z"
    assert [c["target"] for c in work["controls"] if c["action"] == "stop"] == ["z"]
    assert {"reason": "episode_record_unavailable", "task_id": "a"} in snap["works_gaps"]


def test_a_single_later_tree_still_proves_its_own_suffix(tmp_path):
    from ouroboros import delegate_custody as custody

    claim, receipt = _continue_edge("m", "s")
    seed_result(tmp_path, "m", {"status": "cancelled", "continued_by": claim,
                                "metadata": {"continuation": {"work_id": "p"}}})
    seed_result(tmp_path, "s", {"status": "completed", "chat_id": 42, "project_id": "rose",
                                "continuation_admission": receipt})
    assert custody.emit(tmp_path, custody.STARTED, {"run_id": "run-m", "task_id": "m", "root_task_id": "m"})
    [work] = wp.works_snapshot(tmp_path, [], {})["works"]
    assert (work["work_id"], work["episode"]["task_id"], work["outcome"]) == ("p", "s", "completed")
    assert [c["target"] for c in work["controls"] if c["action"] == "stop"] == ["m"]


def test_missing_claims_share_one_fresh_quarantine_read_in_the_closing_snapshot(client, tmp_path, monkeypatch):
    ab, receipt = _continue_edge("a", "b")
    bc, _ = _continue_edge("b", "c", state="bound")
    xy, _ = _continue_edge("x", "y")
    del xy["state"]  # A legacy claim need not say "bound" to be unconfirmed.
    seed_result(tmp_path, "a", {"status": "cancelled", "continued_by": ab})
    seed_result(tmp_path, "b", {"status": "failed", "continuation_admission": receipt, "continued_by": bc})
    seed_result(tmp_path, "x", {"status": "failed", "continued_by": xy})
    seed_result(tmp_path, "ok", {"status": "completed"})
    reads = _occupied_reads(monkeypatch)
    gap = {"binding": None, "latest_task_id": None}
    ok = {"binding": None, "latest_task_id": "ok"}

    def reserve(tid):
        with store.open_store(tmp_path, write=True) as txn:
            txn.set_meta(OCCUPIED, {tid: "quarantined_schema"})
            return txn.meta("freeze_utc"), txn.meta("reconciled")

    markers = reserve("c")
    batch = ["a", "b", "c", "x", "ok"]
    assert resolve(client, task_ids=batch)["tasks"] == {
        "a": gap, "b": gap, "c": gap, "x": {"binding": None, "latest_task_id": "x"}, "ok": ok,
    }
    assert len(reads) == 1
    assert reserve("y") == markers
    assert resolve(client, task_ids=batch)["tasks"] == {
        "a": {"binding": None, "latest_task_id": "b", "next_task_id": "b"},
        "b": {"binding": None, "latest_task_id": "b"}, "c": gap, "x": gap, "ok": ok,
    }
    assert len(reads) == 2
    for snapshot in reads:
        assert all(any(name in sql for sql in snapshot) for name in ("commit_seq", "task_bindings", "write_seq"))

    for raw in (b"", b"{broken", b"[]", b"\xff"):
        with independent_writer(store.store_path(tmp_path)) as conn:
            conn.execute("UPDATE meta SET value=CAST(? AS TEXT) WHERE key=?", (raw, OCCUPIED))
        assert resolve(client, task_ids=batch)["tasks"] == {"a": gap, "b": gap, "c": gap, "x": gap, "ok": ok}
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("DELETE FROM meta WHERE key=?", (OCCUPIED,))
    assert resolve(client, task_ids=["b"])["tasks"]["b"] == {"binding": None, "latest_task_id": "b"}


def test_churn_disqualifies_only_the_paths_that_used_the_moving_claim(client, tmp_path, monkeypatch):
    for tid, target in (("moving", "shared"), ("steady", "shared"), ("free", "absent")):
        claim, _ = _continue_edge(tid, target, state="bound")
        seed_result(tmp_path, tid, {"status": "failed", "continued_by": claim})
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(OCCUPIED, {"shared": "quarantined_schema"})
    reads = _occupied_reads(monkeypatch)
    documents = task_store.episode_documents

    def keep_moving(root, ids):
        rows = documents(root, ids)
        if "moving" in rows:
            seed_result(root, "moving", rows["moving"])
        return rows

    monkeypatch.setattr(task_store, "episode_documents", keep_moving)
    gap = {"binding": None, "latest_task_id": None}
    assert resolve(client, task_ids=["moving"])["tasks"] == {"moving": gap}
    assert not reads
    result = resolve(client, task_ids=["moving", "steady", "free"])
    assert result["placement_revision"] is None
    assert result["tasks"] == {"moving": gap, "steady": gap, "free": {"binding": None, "latest_task_id": "free"}}
    assert len(reads) == 1


def test_mixed_limit_counts_duplicates_and_never_coerces_ids(client):
    result = resolve(client, task_ids=["same"] * 200)
    assert set(result["tasks"]) == {"same"} and result["chats"] == {} and "profile_scope" not in result
    for body in ({"task_ids": ["same"] * 200, "chat_ids": [1]}, {"task_ids": [3]}, {"chat_ids": [True]},
                 {"task_ids": "task"}, {"chat_ids": ["1"]}, {"task_ids": [" padded"]}):
        resolve(client, 400, **body)


def test_a_pending_legacy_import_never_reads_as_unbound_or_runs_from_the_endpoint(client, tmp_path):
    legacy = store_bindings.legacy_path(tmp_path)
    legacy.parent.mkdir(exist_ok=True)
    legacy.write_text(json.dumps({"_schema_version": store_bindings.LEGACY_SCHEMA_VERSION,
                                  "bindings": {"p": {"project_id": "rose", "project_chat_id": 12}}}))
    assert placement_revision(tmp_path) is None
    resolve(client, 503, task_ids=["p"])
    assert legacy.exists() and not (tmp_path / "state/current.sqlite").exists()


def test_registry_replacement_during_the_read_and_a_busy_store_never_prove_absence(client, tmp_path, monkeypatch):
    seed_result(tmp_path, "p", {"status": "completed"})
    state_addresses._EPISODES.clear()
    path = tmp_path / "state/projects.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text('{"projects":[]}')
    read = project_admission.by_chats

    def moved(root, ids):
        found = read(root, ids)
        path.write_text('{"projects":[]}' if found else '{"projects":[{"id":"rose","chat_id":12}]}')
        return found

    monkeypatch.setattr(project_admission, "by_chats", moved)
    resolve(client, 503, task_ids=["p"], chat_ids=[12])
    assert not state_addresses._EPISODES
    resolve(client, 503, chat_ids=[12])
    unavailable_store(monkeypatch)
    assert placement_revision(tmp_path) is None
    resolve(client, 503, task_ids=["p"])


def test_short_snapshots_decode_outside_store_and_bound_overlapping_65_generation_chains(
        client, tmp_path, monkeypatch):
    chain = [f"g{index}" for index in range(WORK_CHAIN_MAX_HOPS + 2)]
    admissions = {}
    for pred, succ in zip(chain, chain[1:]):
        claim, receipt = _continue_edge(pred, succ)
        admissions[succ] = receipt
        body = {"status": "completed", "continued_by": claim}
        if pred in admissions:
            body["continuation_admission"] = admissions[pred]
        seed_result(tmp_path, pred, body)
    seed_result(tmp_path, chain[-1], {"status": "completed", "continuation_admission": admissions[chain[-1]]})
    seed_result(tmp_path, "nan_ep", {"status": "completed"})
    nan_body = json.dumps({"task_id": "nan_ep", "status": "completed", "metric": float("nan"),
                           "result": "payload" * 8000}, allow_nan=True)
    db_path = store.store_path(tmp_path)
    with independent_writer(db_path) as conn:
        conn.execute("UPDATE task_bodies SET body = ? WHERE task_id = 'nan_ep'", (nan_body,))
        conn.execute("INSERT INTO task_bodies(task_id, body) VALUES ('orphan_nan', ?)",
                     (nan_body.replace('nan_ep', 'orphan_nan'),))

    open_depth = 0
    real_open = store.open_store

    @contextlib.contextmanager
    def tracked_open(*args, **kwargs):
        nonlocal open_depth
        open_depth += 1
        try:
            with real_open(*args, **kwargs) as txn:
                yield txn
        finally:
            open_depth -= 1

    monkeypatch.setattr(store, "open_store", tracked_open)
    monkeypatch.setattr(task_store, "open_store", tracked_open)
    monkeypatch.setattr(task_results, "load_task_result",
                        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("live store fallback used")))

    real_decode = task_store._field_documents
    writer_checks = 0

    def decode_outside(pages, keys, **kwargs):
        nonlocal writer_checks
        assert open_depth == 0, "JSON and NaN fallback decoding ran inside an open SQLite transaction"
        rows = real_decode(pages, keys, **kwargs)
        if "nan_ep" in rows:
            assert "result" not in rows["nan_ep"]
            with store.acquisition_budget(0):
                seed_result(tmp_path, "writer_during_nan_decode", {"status": "running"})
            writer_checks += 1
        return rows

    real_admit, loads = wp._admit_stored, json.loads

    def guarded_loads(value, *args, **kwargs):
        assert not open_depth or len(value) < 64000, "large episode capture decoded under the store lock"
        return loads(value, *args, **kwargs)

    def admit_outside(*args, **kwargs):
        assert open_depth == 0, "_admit_stored ran inside an open SQLite transaction"
        return real_admit(*args, **kwargs)

    monkeypatch.setattr(task_store, "_field_documents", decode_outside)
    monkeypatch.setattr(wp, "_admit_stored", admit_outside)
    monkeypatch.setattr(json, "loads", guarded_loads)

    result = resolve(client, task_ids=[chain[0], chain[1], chain[2], "nan_ep", "orphan_nan"])
    assert writer_checks == 1
    assert result["tasks"]["orphan_nan"]["latest_task_id"] == "orphan_nan"
    assert result["tasks"][chain[0]] == {"binding": None, "latest_task_id": None}
    assert result["tasks"][chain[1]] == {"binding": None, "latest_task_id": None}
    assert result["tasks"][chain[2]] == {"binding": None, "next_task_id": chain[3], "latest_task_id": chain[-1]}
    assert result["tasks"]["nan_ep"] == {"binding": None, "latest_task_id": "nan_ep"}


def test_unrelated_commit_seq_skips_repoll_while_absent_to_present_race_rechecks_only_changed_link(
        client, tmp_path, monkeypatch):
    claim_ab, receipt_ab = _continue_edge("a", "b")
    seed_result(tmp_path, "a", {"status": "completed", "continued_by": claim_ab})
    seed_result(tmp_path, "b", {"status": "completed", "continuation_admission": receipt_ab})
    claim_ps, receipt_ps = _continue_edge("p", "s", state="bound")
    seed_result(tmp_path, "p", {"status": "cancelled", "continued_by": claim_ps})

    reads = []
    real_episodes = task_store.episode_documents
    injected_noise = False

    def tracked_episodes(root, ids):
        nonlocal injected_noise
        batch = sorted(ids)
        reads.append(batch)
        rows = real_episodes(root, ids)
        if batch == ["a"] and not injected_noise:
            injected_noise = True
            seed_result(tmp_path, "unrelated_writer", {"status": "running"})
        return rows

    monkeypatch.setattr(task_store, "episode_documents", tracked_episodes)
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, '{unused_without_absent_successor')",
                     (OCCUPIED,))
    unrelated = resolve(client, task_ids=["a"])
    assert unrelated["tasks"]["a"] == {"binding": None, "next_task_id": "b", "latest_task_id": "b"}
    assert unrelated["placement_revision"] == placement_revision(tmp_path)
    assert reads == [["a"], ["b"]]
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("DELETE FROM meta WHERE key = ?", (OCCUPIED,))

    # Counterexample: "p" holds a prepared ("bound") claim for "s" whose mark lags while "s" is initially absent.
    # Right after the walk observes "s" as absent, "s" settles as completed AND "p" is bound to Project "rose"
    # without touching "p"'s task row. Re-verifying only previously-present signatures (or bindings read at start)
    # would stamp {"binding": None, "latest_task_id": "p"} with the final revision.
    reads.clear()
    real_signatures = task_store.signatures
    raced = False

    def race_on_absent_successor(root, task_ids, **kwargs):
        nonlocal raced
        stamps = real_signatures(root, task_ids, **kwargs)
        if not raced and kwargs.get("txn") is None and set(task_ids) == {"s"}:
            raced = True
            assert stamps == {}
            seed_result(tmp_path, "s", {"status": "completed", "continuation_admission": receipt_ps})
            save_bindings(tmp_path, {"bindings": {"p": {"project_id": "rose", "project_chat_id": 12}}})
        return stamps

    monkeypatch.setattr(task_store, "signatures", race_on_absent_successor)
    settled = resolve(client, task_ids=["p"])
    assert raced
    assert settled["tasks"]["p"] == {
        "binding": {"project_id": "rose", "chat_id": 12}, "next_task_id": "s", "latest_task_id": "s",
    }
    assert settled["placement_revision"] == placement_revision(tmp_path)
    assert reads == [["p"], ["s"]]

    monkeypatch.setattr(task_store, "signatures", real_signatures)
    claim_cm, _ = _continue_edge("churn", "moving_s", state="bound")
    seed_result(tmp_path, "churn", {"status": "cancelled", "continued_by": claim_cm})
    seed_result(tmp_path, "moving_s", {"status": "scheduled"})

    def keep_moving(root, ids):
        rows = real_episodes(root, ids)
        if "moving_s" in rows:
            seed_result(tmp_path, "moving_s", {"status": "scheduled"})
        return rows

    monkeypatch.setattr(task_store, "episode_documents", keep_moving)
    unsettled = resolve(client, task_ids=["a", "churn"])
    assert unsettled["placement_revision"] is None
    assert unsettled["tasks"]["a"] == {"binding": None, "next_task_id": "b", "latest_task_id": "b"}
    assert unsettled["tasks"]["churn"] == {"binding": None, "latest_task_id": None}
    assert not any(key[1] in {"churn", "moving_s"} for key in state_addresses._EPISODES)


def test_damaged_records_unsafe_chats_and_inexact_stored_ids_never_poison_batch_or_prove_absence(
        client, tmp_path, monkeypatch):
    good_binding = {"project_id": "rose", "project_chat_id": 12}
    save_bindings(tmp_path, {"bindings": {
        "ok_bound": good_binding,
        "bind_chat1": {"project_id": "rose", "project_chat_id": 1},
        "bind_unsafe": {"project_id": "rose", "project_chat_id": MAX_SAFE_CHAT + 1},
        "bind_neg": {"project_id": "rose", "project_chat_id": -7},
        "bind_inexact": {"project_id": " rose ", "project_chat_id": 12},
        "bind_other_id": {"task_id": "other", "project_id": "rose", "project_chat_id": 12},
        "43": {"task_id": 43, "project_id": "rose", "project_chat_id": 12},
        "bind_corrupt": good_binding,
    }})
    seed_result(tmp_path, "ok_bound", {"status": "completed"})
    seed_result(tmp_path, "ok_plain", {"status": "completed"})
    seed_result(tmp_path, "43", {"status": "completed"})
    seed_result(tmp_path, "utf8_bad", {"status": "completed"})
    seed_result(tmp_path, "missing_body", {"status": "completed"})
    claim_num, receipt_num = _continue_edge("prep_num_succ", "42", state="bound")
    seed_result(tmp_path, "prep_num_succ", {"status": "cancelled", "continued_by": claim_num})
    seed_result(tmp_path, "42", {"status": "completed", "continuation_admission": receipt_num})
    claim_bad, _ = _continue_edge("prep_damaged_succ", "bad_succ", state="bound")
    seed_result(tmp_path, "prep_damaged_succ", {"status": "cancelled", "continued_by": claim_bad})
    seed_result(tmp_path, "bad_succ", {"status": "scheduled"})
    claim_occ, _ = _continue_edge("prep_occupied_succ", "quarantined_succ", state="bound")
    seed_result(tmp_path, "prep_occupied_succ", {"status": "cancelled", "continued_by": claim_occ})
    claim_pad, _ = _continue_edge("prep_inexact_succ", " padded_succ ", state="bound")
    seed_result(tmp_path, "prep_inexact_succ", {"status": "cancelled", "continued_by": claim_pad})

    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(OCCUPIED, {"quarantined_succ": "quarantined_schema"})
    with independent_writer(store.store_path(tmp_path)) as conn:
        conn.execute("UPDATE task_bindings SET facts = '{broken' WHERE task_id = 'bind_corrupt'")
        conn.execute(
            "UPDATE task_bodies SET body = ? WHERE task_id = '42'",
            (json.dumps({"task_id": 42, "status": "completed", "continuation_admission": receipt_num}),),
        )
        conn.execute(
            "UPDATE task_bodies SET body = CAST("
            "X'7b227461736b5f6964223a22757466385f626164222c22737461747573223a22ff227d' AS TEXT) "
            "WHERE task_id = 'utf8_bad'")
        conn.execute("DELETE FROM task_bodies WHERE task_id = 'missing_body'")
        conn.execute("UPDATE task_bodies SET body = '{broken' WHERE task_id = 'bad_succ'")

    (tmp_path / "state/projects.json").write_text(json.dumps({"projects": [
        {"id": "rose", "chat_id": 12},
        {"id": "legacy_main", "chat_id": 1, "working_dir": False},
        {"id": "huge_room", "chat_id": MAX_SAFE_CHAT + 1, "working_dir": False},
        {"id": "old", "chat_id": 13, "lifecycle": "tombstoned"},
    ]}))

    chat_queries, real_by_chats = [], project_admission.by_chats

    def tracked_by_chats(root, ids):
        chat_queries.append(set(ids))
        return real_by_chats(root, ids)

    monkeypatch.setattr(project_admission, "by_chats", tracked_by_chats)
    unsafe_pos = MAX_SAFE_CHAT + 1
    unsafe_neg = -MAX_SAFE_CHAT - 1
    result = resolve(
        client,
        task_ids=[
            "ok_bound", "ok_plain", "bind_chat1", "bind_unsafe", "bind_neg", "bind_inexact",
            "bind_other_id", "43", "bind_corrupt", "42", "prep_num_succ",
            "utf8_bad", "missing_body", "prep_damaged_succ", "prep_occupied_succ", "prep_inexact_succ",
        ],
        chat_ids=[12, 13, 14, 0, 1, unsafe_pos, unsafe_neg],
    )
    assert chat_queries == [{0, 12, 13, 14}]
    assert result["placement_revision"] == placement_revision(tmp_path)
    assert result["tasks"] == {
        "ok_bound": {"binding": {"project_id": "rose", "chat_id": 12}, "latest_task_id": "ok_bound"},
        "ok_plain": {"binding": None, "latest_task_id": "ok_plain"},
        "bind_chat1": None,
        "bind_unsafe": None,
        "bind_neg": None,
        "bind_inexact": None,
        "bind_other_id": None,
        "43": None,
        "bind_corrupt": None,
        "42": {"binding": None, "latest_task_id": None},
        "prep_num_succ": {"binding": None, "latest_task_id": None},
        "utf8_bad": {"binding": None, "latest_task_id": None},
        "missing_body": {"binding": None, "latest_task_id": None},
        "prep_damaged_succ": {"binding": None, "latest_task_id": None},
        "prep_occupied_succ": {"binding": None, "latest_task_id": None},
        "prep_inexact_succ": {"binding": None, "latest_task_id": None},
    }
    expected_chats = {
        "12": True,
        "13": True,
        "14": False,
        "0": False,
        "1": None,
        str(unsafe_pos): None,
        str(unsafe_neg): None,
    }
    assert result["chats"] == expected_chats
    assert resolve(client, chat_ids=[12, 13, 14, 0, 1, unsafe_pos, unsafe_neg])["chats"] == expected_chats


def test_by_chats_failure_preserves_tasks_with_null_chats_and_null_revision_while_profile_change_refuses(
        client, tmp_path, monkeypatch):
    scope = {"current": "0123456789abcdef"}
    client.app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: scope["current"])
    save_bindings(tmp_path, {"bindings": {"early": {"project_id": "rose", "project_chat_id": 12}}})
    seed_result(tmp_path, "ok_task", {"status": "completed"})
    path = tmp_path / "state/projects.json"
    path.write_text('{"projects":[{"id":"rose","chat_id":12,"working_dir":false}]}')

    partial = resolve(client, task_ids=["ok_task", "early"], chat_ids=[12, 14])
    assert partial == {
        "profile_scope": "0123456789abcdef",
        "placement_revision": None,
        "tasks": {
            "ok_task": {"binding": None, "latest_task_id": "ok_task"},
            "early": {"binding": {"project_id": "rose", "chat_id": 12}, "latest_task_id": None},
        },
        "chats": {"12": None, "14": None},
    }
    resolve(client, 503, chat_ids=[12])

    path.write_text('{"projects":[{"id":"rose","chat_id":12}]}')
    real_by_chats = project_admission.by_chats

    def switch_profile_during_read(root, ids):
        scope["current"] = "fedcba9876543210"
        return real_by_chats(root, ids)

    monkeypatch.setattr(project_admission, "by_chats", switch_profile_during_read)
    resolve(client, 503, task_ids=["ok_task"], chat_ids=[12])

    monkeypatch.setattr(project_admission, "by_chats", real_by_chats)
    witness = tmp_path / "state/state.initialized.json"
    witness.write_text(json.dumps({"initialization_id": "reset-1", "phase": "resetting",
                                   "origin": "owner_reset", "work_root_basis": "home"}))
    assert placement_revision(tmp_path) is None
    resolve(client, 503, task_ids=["ok_task"], chat_ids=[12])
