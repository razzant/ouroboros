"""Document custody contracts. No files, credentials or engine transport."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import delegate_documents as documents
from ouroboros.contracts.task_contract import normalize_attachment_manifest
from ouroboros.gateways import claudexor_uploads
from ouroboros.gateways.claudexor import ClaudexorUnavailable


STORE = "store-test"
ROW = {"relpath": "attachments/example.md", "size": 3, "sha256": "a" * 64, "mime": "text/markdown"}
REF = {"kind": "remote", "connection": "build", "ssh_host": "worker.invalid", "engine_home": "/stub/home",
       "store": STORE, "principal": "principal-a"}


def _engine(ref):
    return SimpleNamespace(engine_ref=ref, store_identity=STORE, operations=lambda: [])


@pytest.fixture
def imports(monkeypatch):
    marks, calls, reads = {}, [], []

    def emit(_drive, kind, event, *, required):
        documents.fold_document_import(marks.setdefault(event["task_id"], {}), {**event, "type": kind})

    def post(gateway, _drive, _facts, record, fresh):
        calls.append((gateway.engine_ref, record["import_key"], fresh))
        return {"state": "ready", "resource": {"resourceId": "resource-test"}}

    monkeypatch.setattr(documents, "_import_lock", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(documents, "task_document_imports",
                        lambda _drive, task: marks.get(task, {}).get("document_imports", {}))
    monkeypatch.setattr(documents, "_emit", emit)
    monkeypatch.setattr(documents, "_post", post)
    monkeypatch.setattr(documents, "_retained_bytes", lambda row: reads.append(row["relpath"]) or b"doc")

    def run(task, ref, row=ROW, *, new=""):
        return documents._import(_engine(ref), Path("unused"), task, STORE, row, new, managed=True)

    def carry(task):
        receipts = documents.carried_receipts(ROW, marks[task]["document_imports"])
        return normalize_attachment_manifest([{**ROW, "engine_imports": receipts}])[0]

    return SimpleNamespace(run=run, carry=carry, marks=marks, calls=calls, reads=reads)


def test_carried_receipts_keep_per_recipient_custody(imports):
    first = imports.run("parent", {**REF, "remote_root": "/unused/staging"})
    second_ref = {**REF, "connection": "another"}
    second = imports.run("parent", second_ref, new="second")
    row = imports.carry("parent")
    receipts = row["engine_imports"]
    assert [(r["engine_ref"], r["import_key"]) for r in receipts] == [
        (second_ref, second["import_key"]), (REF, first["import_key"])]
    assert imports.run("child", REF, row)["import_key"] == first["import_key"]
    assert imports.calls[-1] == (REF, first["import_key"], False)
    assert imports.carry("child")["engine_imports"][0]["engine_ref"] == REF
    assert len(imports.reads) == 2  # the child did not read bytes for a ready receipt
    assert "managed_imports" not in imports.marks["child"]
    assert set(imports.marks["parent"]["managed_imports"]) == {first["import_key"], second["import_key"]}


def test_recipient_change_needs_a_new_declaration(imports):
    old = imports.run("parent", REF)
    row = imports.carry("parent")
    updated = {**REF, "principal": "principal-b"}
    with pytest.raises(ClaudexorUnavailable) as refused:
        imports.run("child", updated, row)
    assert refused.value.code == "document_import_recipient_mismatch"
    assert len(imports.calls) == len(imports.reads) == 1
    new = imports.run("child", updated, row, new="chosen-new")
    assert new["import_key"] != old["import_key"]
    assert imports.calls[-1] == (updated, new["import_key"], True)
    assert imports.marks["child"]["managed_imports"][new["import_key"]]["engine_ref"] == updated


def test_legacy_non_remote_receipt_still_replays_but_unproven_remote_does_not(imports):
    original = imports.run("owned-parent", None)
    row = imports.carry("owned-parent")
    assert "engine_ref" not in row["engine_imports"][0]
    assert imports.run("owned-child", None, row)["import_key"] == original["import_key"]
    with pytest.raises(ClaudexorUnavailable) as legacy:
        imports.run("remote-child", REF, row)
    assert legacy.value.code == "document_import_recipient_mismatch"
    partial = normalize_attachment_manifest([{**ROW, "engine_imports": [
        {**row["engine_imports"][0], "engine_ref": {"kind": "remote", "connection": "build"}}]}])[0]
    assert "engine_ref" in partial["engine_imports"][0]
    with pytest.raises(ClaudexorUnavailable) as unknown:
        imports.run("partial-child", None, partial)
    assert unknown.value.code == "document_import_recipient_mismatch"
    assert len(imports.calls) == 2 and len(imports.reads) == 1


def test_release_uses_only_the_recorded_proven_recipient(imports, monkeypatch):
    fact = imports.run("owner", REF)
    entry = imports.marks["owner"]["managed_imports"][fact["import_key"]]
    resolutions, releases = [], []
    reached = _engine(REF)

    def resolve(store, *, engine_ref):
        resolutions.append((store, engine_ref))
        return reached

    monkeypatch.setattr(claudexor_uploads, "resource_release_supported", lambda operations: True)
    monkeypatch.setattr(documents, "_bind_release", lambda *args: "")
    monkeypatch.setattr(documents, "_release", lambda gateway, *_: releases.append(gateway.engine_ref) or "")

    def release(record):
        return documents._release_one(Path("unused"), "owner", record, resolve, lambda fact: None, lambda: "")

    assert release({**entry, "engine_ref": {"kind": "remote", "connection": "build"}}) == "engine_binding_unproven"
    assert not resolutions
    reached.engine_ref = {**REF, "principal": "principal-b"}
    assert release(entry) == "engine_recipient_mismatch" and not releases
    reached.engine_ref = REF
    assert release(entry) == "" and releases == [REF]
    assert resolutions == [(STORE, REF), (STORE, REF)]
