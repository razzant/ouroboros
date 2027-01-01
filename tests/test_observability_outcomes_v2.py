import gzip
import hashlib
import json
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros import observability
from ouroboros.observability import (
    container_blob_bytes,
    persist_call,
    posix_private_modes_supported,
    read_blob_ref,
    redact_projection,
    write_blob,
)
from ouroboros.outcomes import (
    EXECUTION_DEGRADED,
    EXECUTION_FAILED,
    EXECUTION_INFRA_FAILED,
    EXECUTION_OK,
    OBJECTIVE_NOT_EVALUATED,
    RESULT_INFRA_FAILED,
    artifact_bundle_from_result,
    build_verification_ledger,
    derive_loop_outcome,
    maybe_write_verification_artifact,
    normalize_outcome_axes,
    refresh_verification_ledger_artifacts,
)
from ouroboros.utils import sanitize_tool_args_for_log


def _read_gzip_json(path):
    with gzip.open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def test_redactor_records_key_and_value_rules_without_secret_leak():
    query_secret = "query-secret-value-123456"
    basic_secret = "dXNlcjpiYXNpYy1zZWNyZXQtdmFsdWU="
    payload = {
        "OPENAI_API_KEY": "sk-testsecretvalue000000000000",
        "log": "MY_API_KEY=thisisaverylongsecretvalue123456 github_pat_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
        "prompt_tokens": 123,
        "completion_tokens": 45,
        "cached_tokens": 6,
        "token_estimate": 789,
        "reasoning_tokens": 10,
        "model": "anthropic/claude-fable-5",
        "sha256": "a" * 64,
        "path": "/workspace/reports/summary-long-name.json",
        "service": "background-analysis-service",
        "public_url": "https://example.com/public/long-resource-name",
        "nested": {
            "authorization": "Bearer verylongbearertokenvalue123456",
            "access_token": "verylongaccesstokenvalue123456",
            "refreshToken": "verylongrefreshtokenvalue123456",
            "secret": "plainsecretvalue1234567890",
            "secret_key": "secretkeyvalue1234567890",
            "apiKey": "apikeyvalue1234567890",
            "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            "PRIVATE_KEY_PEM": "-----BEGINPRIVATEKEY-----abc1234567890",
            "STRIPE_SECRET_KEY": "stripescretvalue1234567890",
            "bearer_token": "verylongbearertokenvalueabcdef",
            "anthropic_secret": "sk-ant-verylongsecretvalue123456",
            "url": "https://user:pass@example.com/path",
            "request": (
                f"GET https://example.com/path?api_key={query_secret}&model=test "
                f"Authorization: Basic {basic_secret}"
            ),
        },
    }

    redacted = redact_projection(payload)

    rendered = json.dumps(redacted.value)
    assert "sk-testsecretvalue" not in rendered
    assert "thisisaverylongsecretvalue" not in rendered
    assert "github_pat_" not in rendered
    assert "verylongbearertokenvalue" not in rendered
    assert "verylongaccesstokenvalue" not in rendered
    assert "verylongrefreshtokenvalue" not in rendered
    assert "plainsecretvalue" not in rendered
    assert "secretkeyvalue" not in rendered
    assert "apikeyvalue" not in rendered
    assert "wJalrXUtnFEMI" not in rendered
    assert "BEGINPRIVATEKEY" not in rendered
    assert "stripescretvalue" not in rendered
    assert "verylongsecretvalue" not in rendered
    assert "user:pass" not in rendered
    assert query_secret not in rendered
    assert basic_secret not in rendered
    assert redacted.value["prompt_tokens"] == 123
    assert redacted.value["completion_tokens"] == 45
    assert redacted.value["cached_tokens"] == 6
    assert redacted.value["token_estimate"] == 789
    assert redacted.value["reasoning_tokens"] == 10
    assert redacted.value["model"] == "anthropic/claude-fable-5"
    assert redacted.value["sha256"] == "a" * 64
    assert redacted.value["path"] == "/workspace/reports/summary-long-name.json"
    assert redacted.value["service"] == "background-analysis-service"
    assert redacted.value["public_url"] == "https://example.com/public/long-resource-name"
    assert "model=test" in redacted.value["nested"]["request"]
    assert redacted.manifest()["redacted"] is True
    rules = {item["rule"] for item in redacted.manifest()["rules"]}
    assert {
        "basic_auth", "secret_key_name", "secret_query_parameter", "url_credentials",
    } <= rules


def test_redactor_masks_compound_secret_names_without_generic_key_false_positives():
    structured_secret = "ShortSecret1234"
    text_secret = "AnotherSecret5678"
    benign_fields = {
        "author": "AuthorValue1234",
        "authority": "AuthorityVal123",
        "monkey": "MonkeyValue1234",
        "hockey": "HockeyValue1234",
        "keynote": "KeynoteValue123",
    }
    payload = {
        "authtoken": structured_secret,
        **benign_fields,
        "log": "\n".join(
            [f"authtoken: {text_secret}"]
            + [f"{key}: Text{value}" for key, value in benign_fields.items()]
        ),
    }

    redacted = redact_projection(payload)

    assert redacted.value["authtoken"].startswith("***REDACTED[")  # G11 fingerprint
    assert structured_secret not in json.dumps(redacted.value)
    assert text_secret not in redacted.value["log"]
    for key, value in benign_fields.items():
        assert redacted.value[key] == value
        assert f"{key}: Text{value}" in redacted.value["log"]
    rules = {item["rule"] for item in redacted.manifest()["rules"]}
    assert {"secret_key_name", "secret_literal_assignment"} <= rules


def test_tool_schema_parameter_names_stay_readable_while_credential_values_stay_masked():
    """P1 keeps a request's tool schemas reconstructible: a schema name map names parameters."""
    cursor = {"type": "string", "description": "Cursor for the next page"}
    payload = {
        "tools": [{"type": "function", "function": {"name": "list_pages", "parameters": {
            "type": "object", "required": ["q"],
            "properties": {"page_token": cursor, "q": {"type": "string"}, "limit": {"type": "integer", "default": 10},
                           "payload": {}, "strict": True, "filter": {"properties": {"next_token": cursor}},
                           "api_key": {
                "type": "string", "default": "DefaultSecret1234", "examples": ["ExampleSecret1234"]},
                "password": {"anyOf": [{"type": "string", "const": "ConstSecret12345"}, {"type": "null"}]}},
        }}}],
        "input": {"page_token": "CursorValue123456"},
        "listing": {"properties": {"password": "PlainSecret12345"}},
        "malformed": {"type": "object", "properties": {"password": "PlainSecret12345", "n": {"type": "string"}}},
        "data": {"type": "object", "properties": {"password": {"value": "DataSecret123456"}}},  # no schema kind
        "lookalike": {"type": "object", "properties": {"api_key": {"type": "string", "value": "LookalikeSecret1"}}},
    }

    redacted = redact_projection(payload)

    properties = redacted.value["tools"][0]["function"]["parameters"]["properties"]
    assert properties["page_token"] == cursor and properties["q"] == {"type": "string"}
    assert properties["filter"] == {"properties": {"next_token": cursor}} and properties["strict"] is True
    assert properties["api_key"]["type"] == "string"
    rendered = json.dumps(redacted.value)
    assert properties["password"]["anyOf"][1] == {"type": "null"} and properties["limit"]["default"] == 10
    for secret in ("DefaultSecret1234", "ExampleSecret1234", "CursorValue123456", "PlainSecret12345",
                   "ConstSecret12345", "DataSecret123456", "LookalikeSecret1"):
        assert secret not in rendered
    paths = {item["path"] for item in redacted.manifest()["rules"]}
    assert "$.tools[0].function.parameters.properties.page_token" not in paths
    assert "$.tools[0].function.parameters.properties.api_key.default" in paths


def test_redactor_masks_segmented_secret_markers_with_trailing_qualifiers():
    payload = {
        "client_secret_v2": "ClientSecretValue1234",
        "api_key_prod": "ApiKeyValue12345678",
        "monkey": "MonkeyValue1234",
        "hockey": "HockeyValue1234",
        "keynote": "KeynoteValue123",
        "prompt_tokens": 123,
        "completion_token_details": {"cached_tokens": 6},
        "log": "\n".join(
            [
                "client_secret_v2: ClientSecretText1234",
                "api_key_prod=ApiKeyText12345678",
                "monkey: TextMonkeyValue1234",
                "hockey: TextHockeyValue1234",
                "keynote: TextKeynoteValue123",
                "prompt_tokens: 123",
            ]
        ),
    }

    redacted = redact_projection(payload)

    assert redacted.value["client_secret_v2"].startswith("***REDACTED[")
    assert redacted.value["api_key_prod"].startswith("***REDACTED[")
    rendered = json.dumps(redacted.value)
    assert "ClientSecretValue1234" not in rendered
    assert "ApiKeyValue12345678" not in rendered
    assert "ClientSecretText1234" not in redacted.value["log"]
    assert "ApiKeyText12345678" not in redacted.value["log"]
    assert redacted.value["monkey"] == "MonkeyValue1234"
    assert redacted.value["hockey"] == "HockeyValue1234"
    assert redacted.value["keynote"] == "KeynoteValue123"
    assert redacted.value["prompt_tokens"] == 123
    assert redacted.value["completion_token_details"] == {"cached_tokens": 6}
    assert "monkey: TextMonkeyValue1234" in redacted.value["log"]
    assert "hockey: TextHockeyValue1234" in redacted.value["log"]
    assert "keynote: TextKeynoteValue123" in redacted.value["log"]
    assert "prompt_tokens: 123" in redacted.value["log"]


def test_persist_call_writes_private_full_and_redacted_refs(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    # Built by concatenation so the staged source never contains a literal PAT pattern.
    payload = {"tool": "run_command", "args": {"token": "ghp_" + "abcdefghijklmnopqrstuvwxyz123456"}}

    refs = persist_call(
        tmp_path,
        task_id="task-1",
        call_id="call-1",
        call_type="tool_call",
        payload=payload,
        manifest={"model": "test/model"},
    )

    manifest_path = tmp_path / "observability" / "calls" / "task-1" / "call-1.json"
    container = tmp_path / "observability" / "call_containers" / "task-1.sqlite"
    assert manifest_path.exists()
    if posix_private_modes_supported():
        assert os.stat(tmp_path / "observability").st_mode & 0o777 == 0o700
        assert os.stat(container.parent).st_mode & 0o777 == 0o700
        assert os.stat(container).st_mode & 0o777 == 0o600
        assert os.stat(manifest_path.parent).st_mode & 0o777 == 0o700
        assert os.stat(manifest_path).st_mode & 0o777 == 0o600

    assert "full_payload_ref" not in refs
    assert "redacted_projection" not in refs
    projection = json.loads(container_blob_bytes(tmp_path, refs["redacted_projection_ref"]))
    assert projection["args"]["token"].startswith("***REDACTED[")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Default: the authoritative blob is REDACTED so no raw secret lands on disk;
    # structure is preserved and the redaction is declared honestly.
    assert manifest["full_payload_redacted"] is True
    assert refs["full_payload_redacted"] is True
    assert json.loads(container_blob_bytes(tmp_path, manifest["full_payload_ref"]))["args"]["token"].startswith(
        "***REDACTED[")
    assert b"ghp_" not in container.read_bytes()
    assert manifest["call_type"] == "tool_call"
    assert manifest["redaction"]["redacted"] is True
    assert manifest["full_payload_ref"]["sha256"]
    assert refs["manifest_ref"]["sha256"] == __import__("hashlib").sha256(manifest_path.read_bytes()).hexdigest()


def test_persist_call_keep_raw_override_preserves_exact_authoritative_payload(
    tmp_path, monkeypatch,
):
    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    payload = {
        "messages": [
            {
                "role": "tool",
                "content": {"token": "actor-visible-token-shaped-evidence"},
            },
        ],
    }

    refs = persist_call(
        tmp_path,
        task_id="task-checkpoint",
        call_id="checkpoint-1",
        call_type="context_compaction_checkpoint",
        payload=payload,
        keep_raw=True,
    )

    manifest = json.loads(
        (tmp_path / "observability" / "calls" / "task-checkpoint" / "checkpoint-1.json")
        .read_text(encoding="utf-8")
    )
    assert manifest["full_payload_redacted"] is False
    assert refs["full_payload_redacted"] is False
    assert read_blob_ref(tmp_path, manifest["full_payload_ref"]) == payload
    projection = read_blob_ref(tmp_path, refs["redacted_projection_ref"])
    assert projection["messages"][0]["content"]["token"].startswith("***REDACTED[")
    assert manifest["full_payload_ref"]["sha256"] != refs["redacted_projection_ref"]["sha256"]


def test_persist_call_keep_raw_env_persists_unredacted(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", "1")
    payload = {"tool": "run_command", "args": {"token": "ghp_" + "abcdefghijklmnopqrstuvwxyz123456"}}
    refs = persist_call(
        tmp_path, task_id="task-1", call_id="call-1", call_type="tool_call",
        payload=payload, manifest={"model": "test/model"},
    )
    manifest_path = tmp_path / "observability" / "calls" / "task-1" / "call-1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # KEEP_RAW: authoritative blob holds the raw payload; the redacted projection is separate.
    assert manifest["full_payload_redacted"] is False
    assert refs["full_payload_redacted"] is False
    assert json.loads(container_blob_bytes(tmp_path, manifest["full_payload_ref"]))["args"]["token"].startswith("ghp_")
    projection = json.loads(container_blob_bytes(tmp_path, refs["redacted_projection_ref"]))
    assert projection["args"]["token"].startswith("***REDACTED[")
    assert manifest["full_payload_ref"]["path"] != refs["redacted_projection_ref"]["path"]


def test_write_blob_accepts_concurrent_same_payload_publish(tmp_path):
    payload = {"message": "same reviewer response", "usage": {"prompt_tokens": 1}}

    with ThreadPoolExecutor(max_workers=8) as pool:
        refs = list(pool.map(lambda _: write_blob(tmp_path, payload), range(16)))

    assert len({ref["sha256"] for ref in refs}) == 1
    assert all(ref["compressed_size"] == os.stat(ref["path"]).st_size for ref in refs)
    assert read_blob_ref(tmp_path, refs[0]) == payload


def _request_view(index: int) -> dict:
    return {"messages": [{"role": "system", "content": "SYSTEM Ω " * 200},
                         {"role": "user", "content": f"turn {index}: inspect the project"}],
            "tools": [{"type": "function", "function": {"name": f"tool_{n}", "parameters": {"type": "object"}}}
                      for n in range(4)]}


def _call_container_opens(monkeypatch, container):
    from ouroboros import store

    opens, real_connect = [], store.counted_connect

    def counted(*args, **kwargs):
        if pathlib.Path(args[1]) == container:
            opens.append(args[1])
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(store, "counted_connect", counted)
    return opens


def test_a_task_call_keeps_every_body_in_its_private_call_container(tmp_path, monkeypatch):
    from ouroboros import task_source_views as tsv

    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    container = tmp_path / "observability" / "call_containers" / "task-1.sqlite"
    calls_dir = tmp_path / "observability" / "calls" / "task-1"
    opens = _call_container_opens(monkeypatch, container)
    refs = [persist_call(tmp_path, task_id="task-1", call_id=f"llm_{index}_request", call_type="llm_request",
                         payload=_request_view(index)) for index in range(2)]
    refs.append(persist_call(tmp_path, task_id="task-1", call_id="tool_1", call_type="tool_call",
                             payload={"tool": "read_file", "result": "private needle"}))
    assert len(opens) == 3, "one container open (and so one transaction) per call"
    assert not (tmp_path / "observability" / "blobs").exists() or not any(
        (tmp_path / "observability" / "blobs").iterdir())
    assert sorted(path.name for path in calls_dir.iterdir()) == ["llm_0_request.json", "llm_1_request.json",
                                                                  "tool_1.json"]
    for index, ref in enumerate(refs):
        manifest = json.loads((calls_dir / pathlib.Path(ref["manifest_ref"]["path"]).name).read_text(encoding="utf-8"))
        body = manifest["full_payload_ref"]
        assert body["task_id"] == "task-1" and body["compressed_size"] == 0
        raw = container_blob_bytes(tmp_path, body)
        expected = _request_view(index) if index < 2 else {"tool": "read_file", "result": "private needle"}
        assert raw == observability._json_bytes(expected)
        assert container_blob_bytes(tmp_path, {key: value for key, value in body.items() if key != "task_id"},
                                    task_id="task-1") == raw
        if index < 2:
            assert all(part.get("task_id") == "task-1" for part in manifest.get("shared_parts") or [])
    assert not container.is_relative_to(tmp_path / "task_results")
    for root in (tmp_path, tmp_path / "task_results" / "artifacts" / "task-1"):
        matches, *_rest = tsv.search_container_sources(root, "private needle", regex=False)
        assert matches == [], matches


def test_the_call_container_reader_answers_like_the_loose_reader(tmp_path):
    from ouroboros.evidence_packs import EvidenceCorrupt

    ref = observability.write_blob(tmp_path, {"answer": "x" * 64}, task_id="task-r")
    assert ref["task_id"] == "task-r" and not pathlib.Path(ref["path"]).exists()
    raw = container_blob_bytes(tmp_path, ref)
    assert json.loads(raw) == {"answer": "x" * 64}
    assert container_blob_bytes(tmp_path, {**ref, "sha256": "0" * 64}) is None, "no such row"
    assert container_blob_bytes(tmp_path, ref, task_id="task-none") is None, "no such container"
    assert container_blob_bytes(tmp_path, {key: value for key, value in ref.items() if key != "task_id"}) is None
    with pytest.raises(ValueError, match="byte limit"):
        container_blob_bytes(tmp_path, ref, max_bytes=8)
    with pytest.raises(ValueError, match="unexpected kind"):
        container_blob_bytes(tmp_path, ref, expected_kind="txt")
    with pytest.raises(EvidenceCorrupt):
        container_blob_bytes(tmp_path, {**ref, "size": ref["size"] + 1})
    seen = []

    def refuse(path):
        seen.append(path)
        raise PermissionError("not admitted")

    with pytest.raises(PermissionError, match="not admitted"):
        container_blob_bytes(tmp_path, ref, admit=refuse)
    assert seen == [tmp_path / "observability" / "call_containers" / "task-r.sqlite"]


def test_a_call_container_body_reads_through_the_reader_chain_with_and_without_a_task_hint(tmp_path):
    refs = persist_call(tmp_path, task_id="task-chain", call_id="c1", call_type="llm_request", payload=_request_view(3))
    manifest = json.loads(pathlib.Path(refs["manifest_ref"]["path"]).read_text(encoding="utf-8"))
    body, projection = manifest["full_payload_ref"], refs["redacted_projection_ref"]
    assert not pathlib.Path(body["path"]).exists() and body["task_id"] == "task-chain"
    unhinted = {key: value for key, value in body.items() if key != "task_id"}
    assert read_blob_ref(tmp_path, body) == _request_view(3), "the ref names its task"
    assert read_blob_ref(tmp_path, unhinted, task_id="task-chain") == _request_view(3), "the caller names it"
    assert read_blob_ref(tmp_path, projection)["messages"][1]["content"] == "turn 3: inspect the project"
    with pytest.raises(FileNotFoundError):
        read_blob_ref(tmp_path, unhinted)  # no task named: no container is guessed
    seen = []

    def refuse_the_container(path):
        seen.append(pathlib.Path(path))
        if pathlib.Path(path).suffix == ".sqlite":
            raise PermissionError("not admitted")

    with pytest.raises(PermissionError, match="not admitted"):
        read_blob_ref(tmp_path, body, admit=refuse_the_container)
    assert seen[-1] == tmp_path / "observability" / "call_containers" / "task-chain.sqlite"


@pytest.mark.parametrize("skeleton_in", ["container", "loose"])
def test_a_view_whose_parts_lie_loose_in_the_container_and_in_a_legacy_pack_reads_byte_exact(tmp_path, skeleton_in):
    from ouroboros import evidence_packs as packs
    from ouroboros.shared_values import tokenize
    from tests import _legacy_packs as legacy

    view = {"messages": [{"role": "system", "content": "loose " * 300}, {"role": "user", "content": "packed " * 300},
                         {"role": "assistant", "content": "in the container " * 300}]}
    tokenized = tokenize(view, observability._json_bytes)
    digest, size = tokenized.whole_digest()
    loose_part, packed_part, held_part = [hashlib.sha256(observability._json_bytes(message)).hexdigest()
                                          for message in view["messages"]]
    name = observability.call_body_name
    observability._store_bodies(tmp_path, "", {name(loose_part, "json"): tokenized.parts[loose_part],
                                               name(packed_part, "json"): tokenized.parts[packed_part]})
    legacy.write_pack(tmp_path, "older-task", 1, [legacy.member(tokenized.parts[packed_part])])
    packs.ensure_index(tmp_path)
    (tmp_path / "observability" / "blobs" / f"{name(packed_part, 'json')}.gz").unlink()
    held = {name(held_part, "json"): tokenized.parts[held_part]}
    skeleton = {name(digest, "json", shared=True): tokenized.skeleton}
    observability._store_bodies(tmp_path, "task-mix", {**held, **skeleton} if skeleton_in == "container" else held)
    if skeleton_in == "loose":
        observability._store_bodies(tmp_path, "", skeleton)
    ref = {"sha256": digest, "kind": "json", "encoding": "gzip", "size": size, "task_id": "task-mix",
           "path": str(tmp_path / "observability" / "blobs" / f"{name(digest, 'json')}.gz")}
    raw = observability.read_blob_ref(tmp_path, ref, raw_bytes=True)
    assert raw == observability._json_bytes(view) and len(raw) == size


@pytest.mark.parametrize("scope", ["llm", "review", "system:ui_translation"])
def test_a_scope_that_is_no_task_keeps_loose_gzip_bodies(tmp_path, scope):
    refs = persist_call(tmp_path, task_id=scope, call_id="c1", call_type="llm_request", payload=_request_view(0))
    assert "task_id" not in refs["redacted_projection_ref"]
    assert (tmp_path / "observability" / "blobs").is_dir() and any((tmp_path / "observability" / "blobs").glob("*.gz"))
    assert not (tmp_path / "observability" / "call_containers").exists()
    assert read_blob_ref(tmp_path, refs["redacted_projection_ref"]) == _request_view(0)


def test_a_call_container_that_refuses_the_write_leaves_the_call_recorded(tmp_path, caplog):
    import contextlib
    import logging
    import sqlite3

    from ouroboros import store, task_source_store as tss
    from ouroboros.llm_observability import persist_observed_call

    persist_call(tmp_path, task_id="task-busy", call_id="c0", call_type="llm_response",
                 payload={"message": {"content": "first"}})
    container = tss.call_container_path(tmp_path, "task-busy")
    with store.acquisition_budget(0.2), contextlib.closing(sqlite3.connect(str(container), isolation_level=None)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM source").fetchone()  # a reader holds the file past the timeout
        with caplog.at_level(logging.WARNING, logger="ouroboros.observability"):
            receipts = [persist_observed_call(tmp_path, payload={"message": {"content": f"held {index}"}},
                                              task_id="task-busy", call_id=f"c{index}", call_type="llm_response")
                        for index in (1, 2)]
        reader.execute("ROLLBACK")
    assert len([record for record in caplog.records if str(container) in record.getMessage()]) == 1
    for index, receipt in zip((1, 2), receipts):
        assert receipt["manifest_ref"]["sha256"], receipt
        manifest = json.loads(pathlib.Path(receipt["manifest_ref"]["path"]).read_text(encoding="utf-8"))
        body = manifest["full_payload_ref"]
        assert body["compressed_size"] == pathlib.Path(body["path"]).stat().st_size
        if posix_private_modes_supported():
            assert os.stat(body["path"]).st_mode & 0o777 == 0o600
        assert read_blob_ref(tmp_path, body) == {"message": {"content": f"held {index}"}}


@pytest.mark.parametrize("lock_refuses", [False, True], ids=["acquired-after-close", "refused-after-close"])
def test_a_closed_publication_cannot_reach_loose_after_the_container_lock(tmp_path, monkeypatch, lock_refuses):
    from contextlib import contextmanager
    from errno import EAGAIN

    from ouroboros import task_source_store as tss
    from ouroboros.task_custody import PublicationClosed, publication_fence

    lock, closed = tss._writer_lock, False

    @contextmanager
    def close_during_acquisition(path, **kw):
        nonlocal closed
        with lock(path, **kw) as deadline:
            closed = True
            if lock_refuses:
                raise tss.ContainerLockBusy(EAGAIN, "writer lock timed out")
            yield deadline  # the real put_sources raises its own PublicationClosed past this seam

    monkeypatch.setattr(tss, "_writer_lock", close_during_acquisition)
    monkeypatch.setattr(observability, "_held_gzip", lambda *_: pytest.fail("probed loose after publication closed"))
    with publication_fence(lambda: closed), pytest.raises(PublicationClosed):
        persist_call(tmp_path, task_id="closed", call_id="c1", call_type="llm_request", payload=_request_view(1))
    assert closed and not observability.call_manifest_path(tmp_path, "closed", "c1").exists()
    assert not (tmp_path / "observability" / "blobs").exists()


def test_retained_manifest_admits_logical_version_before_opening_its_container(tmp_path):
    from ouroboros.context_attempt_reader import _admit_record
    from ouroboros.source_retention import manifest_version_ref
    from ouroboros.task_source_store import call_container_path

    task, seen = "archive", []
    ref = observability.write_call_manifest(tmp_path, task_id=task, call_id="c1", manifest={"example": "old"})
    path = pathlib.Path(ref["path"])
    original = path.read_bytes()
    observability.write_blob_bytes(tmp_path, original, kind="txt", task_id=task)
    path.unlink()
    version = pathlib.Path(manifest_version_ref(tmp_path, ref["sha256"])["path"])
    assert not version.exists()
    admit_record = _admit_record(len(original))

    def admit(path):
        seen.append(path)
        admit_record(path)

    raw, manifest = observability.read_call_manifest_ref(
        tmp_path, ref, task_id=task, with_raw=True, max_bytes=len(original), admit=admit)
    assert raw == original and manifest["example"] == "old"
    assert seen == [version, call_container_path(tmp_path, task)]


@pytest.mark.parametrize("damage", ["future_schema", "foreign_file"])
def test_a_call_container_of_another_schema_or_program_leaves_the_call_recorded(tmp_path, monkeypatch, damage):
    import contextlib
    import sqlite3

    from ouroboros import task_source_store as tss
    from ouroboros.llm_observability import persist_observed_call

    task = f"task-{damage.replace('_', '-')}"
    persist_call(tmp_path, task_id=task, call_id="c0", call_type="llm_response", payload={"message": {"content": "0"}})
    container = tss.call_container_path(tmp_path, task)
    with contextlib.closing(sqlite3.connect(str(container))) as conn:
        if damage == "future_schema":
            conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
            conn.commit()
        else:
            conn.execute("PRAGMA application_id = 1")
    before = container.read_bytes()
    receipt = persist_observed_call(tmp_path, payload={"message": {"content": "after"}}, task_id=task,
                                    call_id="c1", call_type="llm_response")
    assert receipt["manifest_ref"]["sha256"], receipt
    body = json.loads(pathlib.Path(receipt["manifest_ref"]["path"]).read_text(encoding="utf-8"))["full_payload_ref"]
    assert pathlib.Path(body["path"]).is_file(), "the refused container's call is published as a loose file"
    assert read_blob_ref(tmp_path, body) == {"message": {"content": "after"}}
    assert container.read_bytes() == before, "the file that is not this body's container is left as it was"


def test_loop_outcome_distinguishes_success_empty_and_provider_failure():
    ok = derive_loop_outcome("done", {"rounds": 1}, {"tool_calls": []})
    assert ok["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert ok["outcome_axes"]["objective"]["status"] == OBJECTIVE_NOT_EVALUATED
    assert ok["failure"] is None

    empty = derive_loop_outcome("", {"rounds": 1}, {"tool_calls": []})
    assert empty["outcome_axes"]["execution"]["status"] == EXECUTION_FAILED
    assert empty["reason_code"] == "empty_final_text"

    infra = derive_loop_outcome(
        "ignored",
        {"result_status": RESULT_INFRA_FAILED, "reason_code": "llm_api_error"},
        {"tool_calls": []},
    )
    assert infra["outcome_axes"]["execution"]["status"] == EXECUTION_INFRA_FAILED
    assert infra["failure"]["kind"] == "provider"

    runtime_error = derive_loop_outcome(
        "⚠️ Error during processing: RuntimeError: boom",
        {"rounds": 1, "execution_status": "infra_failed", "reason_code": "task_exception"},
        {"tool_calls": []},
    )
    assert runtime_error["outcome_axes"]["execution"]["status"] == EXECUTION_INFRA_FAILED
    assert runtime_error["reason_code"] == "task_exception"
    assert runtime_error["failure"]["kind"] == "runtime"

    deep_unavailable = derive_loop_outcome(
        "❌ Deep self-review unavailable: no key",
        {},
        {"tool_calls": []},
    )
    assert deep_unavailable["outcome_axes"]["execution"]["status"] == EXECUTION_INFRA_FAILED
    assert deep_unavailable["reason_code"] == "deep_self_review_unavailable"

    tool_failure = derive_loop_outcome(
        "Created the file.",
        {"rounds": 2},
        {"tool_calls": [{
            "tool": "run_command",
            "is_error": True,
            "status": "artifact_output_error",
            "result": "⚠️ ARTIFACT_OUTPUT_ERROR: command succeeded but declared output registration failed.",
        }]},
    )
    assert tool_failure["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert tool_failure["reason_code"] == "final_message"
    assert tool_failure["failure"] is None
    assert tool_failure["outcome_axes"]["execution"]["unresolved_tool_errors"][0]["status"] == "artifact_output_error"
    # A command whose declared output never registered is loud (owner 09.11, A): a promised file is missing.
    assert "details_only" not in tool_failure["outcome_axes"]["execution"]["unresolved_tool_errors"][0]
    assert tool_failure["outcome_axes"]["objective"]["warning"] == "residual_tool_errors_without_review"

    answer_with_tool_error = derive_loop_outcome(
        "FINAL ANSWER: 42",
        {"rounds": 2},
        {"tool_calls": [{
            "tool": "run_command",
            "is_error": True,
            "status": "tool_failure",
            "result": "bad probe",
        }]},
    )
    assert answer_with_tool_error["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert answer_with_tool_error["outcome_axes"]["execution"]["reason_code"] == "final_message"
    assert answer_with_tool_error["reason_code"] == "final_message"
    assert answer_with_tool_error["failure"] is None
    assert answer_with_tool_error["final_answer"] == "42"

    stale_latch = derive_loop_outcome(
        "I kept working and hit a tool issue.",
        {"rounds": 2},
        {
            "best_valid_final_answer": "draft",
            "best_valid_final_answer_tools": 0,
            "tool_calls": [{
                "tool": "run_command",
                "is_error": True,
                "status": "tool_failure",
                "result": "bad probe",
            }],
        },
    )
    assert stale_latch["final_answer"] == ""
    assert stale_latch["reason_code"] == "final_message"

    # A2 (v6.50.2): an access-policy block on a READ-ONLY exploratory tool is honest
    # telemetry, not a degraded execution — the agent simply could not look there. It is
    # routed to a fully-ignored bucket (recorded as ignored_tool_errors) and never sets
    # tool_failure or a residual warning.
    for tool_name, status in (
        ("web_search", "resource_constraint_blocked"),
        ("read_file", "resource_policy_blocked"),
    ):
        policy_block = derive_loop_outcome(
            "Done.",
            {"rounds": 1},
            {"tool_calls": [{
                "tool": tool_name,
                "is_error": True,
                "status": status,
                "result": f"⚠️ {status.upper()}: blocked",
            }]},
        )
        execution = policy_block["outcome_axes"]["execution"]
        assert execution["status"] == EXECUTION_OK
        assert policy_block["reason_code"] == "final_message"
        assert policy_block["failure"] is None
        assert execution["ignored_tool_errors"][0]["status"] == status

    # v6.57.0 (1.3): a POLICY refusal on a write/shell tool (run_command) is telemetry,
    # NOT a degraded execution and NOT a tool_failure headline — the runtime said "no" to
    # this action; the agent's work is judged on the objective/review axis. It lands in the
    # dedicated policy_denials bucket (owner-approved: the site-presentation incident where
    # integration_blocked/LIST_FILES forced degraded/tool_failure over a shipped site).
    policy_write_block = derive_loop_outcome(
        "Done.",
        {"rounds": 1},
        {"tool_calls": [{
            "tool": "run_command",
            "is_error": True,
            "status": "resource_policy_blocked",
            "result": "⚠️ RESOURCE_POLICY_BLOCKED: blocked",
        }]},
    )
    execution = policy_write_block["outcome_axes"]["execution"]
    assert execution["status"] == EXECUTION_OK
    assert policy_write_block["reason_code"] == "final_message"
    assert policy_write_block["failure"] is None
    assert execution["policy_denials"][0]["status"] == "resource_policy_blocked"

    # A real tool error remains unresolved evidence; the delivered answer's
    # execution status is not inferred from the number of unsuccessful calls.
    real_error = derive_loop_outcome(
        "Done.",
        {"rounds": 1},
        {"tool_calls": [{
            "tool": "run_command",
            "is_error": True,
            "status": "error",
            "result": "⚠️ unexpected error",
        }]},
    )
    assert real_error["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert real_error["reason_code"] == "final_message"
    assert real_error["outcome_axes"]["execution"]["unresolved_tool_errors"][0]["status"] == "error"


def test_a_listing_miss_then_a_success_elsewhere_leaves_execution_ok(tmp_path):
    """Owner item I27: a read-only discovery miss does not colour the outcome.

    The live case listed a folder whose name carried a non-breaking space, got a
    first-class LIST_FILES_ERROR, found the right spelling on the very next call
    and STILL finished as tool_failure / "Done with warnings": the recovery scan
    credits a later success only for the SAME target signature, and a differently
    spelled path can never match it. The producer names the miss instead, so no
    failure is recorded to recover from and the scan stays untouched.

    Run through the real registry, so this pins the producer and the outcome
    together rather than a hand-written trace row."""
    from ouroboros.loop_tool_execution import _typed_execution_failure
    from ouroboros.project_dialogue import completion_status_label
    from ouroboros.tools.registry import ToolRegistry

    repo = tmp_path / "repo"
    (repo / "ML Conf 2").mkdir(parents=True)
    drive = tmp_path / "drive"
    drive.mkdir()
    tools = ToolRegistry(repo_dir=repo, drive_root=drive)

    # The exact live shape: a NON-BREAKING space instead of a space.
    nbsp_spelling = "ML\u00a0Conf 2"
    miss = tools.execute_result("list_files", {"path": nbsp_spelling})
    assert miss.text.startswith("⚠️ LIST_FILES_NOT_FOUND:")
    assert (miss.status, miss.code) == ("ok", "LEGACY_WARNING")
    assert _typed_execution_failure(True, miss) is False
    found = tools.execute_result("list_files", {"path": "ML Conf 2"})
    assert found.status == "ok" and not found.text.startswith("⚠️")

    outcome = derive_loop_outcome(
        "FINAL ANSWER: the deck folder is empty",
        {"rounds": 2},
        {"tool_calls": [
            {"tool": "list_files", "args": {"path": nbsp_spelling}, "result": miss.text,
             "status": miss.status, "is_error": _typed_execution_failure(True, miss)},
            {"tool": "list_files", "args": {"path": "ML Conf 2"}, "result": found.text,
             "status": found.status, "is_error": _typed_execution_failure(True, found)},
        ]},
    )
    assert outcome["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert outcome["outcome_axes"]["execution"]["reason_code"] != "tool_failure"
    assert outcome["failure"] is None
    assert completion_status_label({"status": "completed", **outcome}, {}) == "Done"


def test_forced_finalization_with_answer_is_best_effort():
    """Deadline/budget/round-limit forced finalization with a REAL extracted
    model answer is the typed best_effort shelf, not a failure. Structural
    gate: forced reason code + the loop's typed _best_effort_extracted fact +
    non-empty text; punctuation does not establish provenance."""
    from ouroboros.outcomes import EXECUTION_BEST_EFFORT, derive_loop_outcome

    for reason in ("budget_exhausted", "round_limit", "finalization_grace", "deadline_local"):
        outcome = derive_loop_outcome(
            "Partial result: 3 of 5 modules fixed. Unverified: integration tests.",
            {"execution_status": "failed", "reason_code": reason, "_best_effort_extracted": True},
            {"tool_calls": [], "reasoning_notes": []},
        )
        execution = outcome["outcome_axes"]["execution"]
        assert execution["status"] == EXECUTION_BEST_EFFORT, reason
        assert execution["reason_code"] == reason
        assert execution["failure"] is None

    # Host fallback text WITHOUT the typed extraction fact stays failed —
    # "🚫 Task rejected..." / "Task spent $..." strings are not model answers.
    fallback = derive_loop_outcome(
        "🚫 Task rejected. Total budget exhausted. Please increase TOTAL_BUDGET in settings.",
        {"execution_status": "failed", "reason_code": "budget_exhausted"},
        {"tool_calls": [], "reasoning_notes": []},
    )
    assert fallback["outcome_axes"]["execution"]["status"] == "failed"
    unmarked = derive_loop_outcome(
        "Task spent $4.5 (>50% of remaining $8.0). Budget exhausted.",
        {"execution_status": "failed", "reason_code": "budget_exhausted"},
        {"tool_calls": [], "reasoning_notes": []},
    )
    assert unmarked["outcome_axes"]["execution"]["status"] == "failed"

    # Empty text stays a real failure even with the fact set.
    empty = derive_loop_outcome(
        "", {"execution_status": "failed", "reason_code": "round_limit", "_best_effort_extracted": True},
        {"tool_calls": [], "reasoning_notes": []},
    )
    assert empty["outcome_axes"]["execution"]["status"] == "failed"

    # Genuine extracted answers can start with either former error marker.
    for marker_text in (
        "⚠️ Three modules fixed; integration tests remain unverified.",
        "❌ The login test still fails. The saved patch fixes the other two cases.",
    ):
        marker = derive_loop_outcome(
            marker_text,
            {"execution_status": "failed", "reason_code": "round_limit", "_best_effort_extracted": True},
            {"tool_calls": [], "reasoning_notes": []},
        )
        execution = marker["outcome_axes"]["execution"]
        assert execution["status"] == EXECUTION_BEST_EFFORT, marker_text
        assert execution["reason_code"] == "round_limit" and execution["failure"] is None

    for notice in ("⚠️ Task exceeded MAX_ROUNDS (200).",
                   "❌ Deep self-review unavailable: configure OUROBOROS_MODEL_DEEP_SELF_REVIEW."):
        unextracted = derive_loop_outcome(
            notice, {"execution_status": "failed", "reason_code": "round_limit"},
            {"tool_calls": [], "reasoning_notes": []},
        )
        assert unextracted["outcome_axes"]["execution"]["status"] == "failed", notice

    # Non-forced failure reasons keep failing regardless of text/fact.
    other = derive_loop_outcome(
        "some text",
        {"execution_status": "failed", "reason_code": "llm_empty_response", "_best_effort_extracted": True},
        {"tool_calls": [], "reasoning_notes": []},
    )
    assert other["outcome_axes"]["execution"]["status"] == "failed"


def test_outcome_tier_aggregation_and_objective_mapping():
    """Reviewer outcome_tier drives the objective axis: solved->pass (with the
    false-solved veto), best_effort->best_effort, blocked_with_evidence->fail."""
    from ouroboros.outcomes import OBJECTIVE_BEST_EFFORT, derive_loop_outcome

    def _trace(tier: str, signal: str = "PASS"):
        return {
            "tool_calls": [], "reasoning_notes": [],
            "review_runs": [{
                "aggregate_signal": signal,
                "actors": [{"status": "ok", "parsed": {"verdict": signal, "outcome_tier": tier}}],
            }],
        }

    solved = derive_loop_outcome("done", {}, _trace("solved", "PASS"))
    assert solved["outcome_axes"]["objective"]["status"] == "pass"
    assert solved["outcome_axes"]["objective"]["outcome_tier"] == "solved"

    best = derive_loop_outcome("partial", {}, _trace("best_effort", "DEGRADED"))
    assert best["outcome_axes"]["objective"]["status"] == OBJECTIVE_BEST_EFFORT

    blocked = derive_loop_outcome("blocked", {}, _trace("blocked_with_evidence", "FAIL"))
    assert blocked["outcome_axes"]["objective"]["status"] == "fail"

    # False-solved veto: reviewer verdict FAIL blocks a solved tier claim.
    veto = derive_loop_outcome("claims done", {}, _trace("solved", "FAIL"))
    assert veto["outcome_axes"]["objective"]["status"] == "fail"

    # Conservative: a solved claim inside a DEGRADED review (quorum not met)
    # keeps the pre-feature degraded objective, never upgrades to pass.
    degraded_solved = derive_loop_outcome("claims done", {}, _trace("solved", "DEGRADED"))
    assert degraded_solved["outcome_axes"]["objective"]["status"] == "degraded"

    # Worst-tier-wins across actors.
    multi = {
        "tool_calls": [], "reasoning_notes": [],
        "review_runs": [{
            "aggregate_signal": "DEGRADED",
            "actors": [
                {"status": "ok", "parsed": {"outcome_tier": "solved"}},
                {"status": "ok", "parsed": {"outcome_tier": "best_effort"}},
            ],
        }],
    }
    agg = derive_loop_outcome("x", {}, multi)
    assert agg["outcome_axes"]["review"]["outcome_tier"] == "best_effort"

    # No tier -> legacy review-status mapping unchanged.
    legacy = derive_loop_outcome("x", {}, {
        "tool_calls": [], "reasoning_notes": [],
        "review_runs": [{"aggregate_signal": "PASS", "actors": [{"status": "ok", "parsed": {"verdict": "PASS"}}]}],
    })
    assert legacy["outcome_axes"]["objective"]["status"] == "pass"
    assert "outcome_tier" not in legacy["outcome_axes"]["objective"]


def test_outcome_tier_quorum_pass_not_poisoned_by_dissenting_slot():
    """A quorum PASS must take its tier from the CONTRIBUTING PASS actors only; a
    single dissenting/degraded slot's pessimistic tier must not drag the objective
    to fail (same non-surrender rule as the aggregate-signal quorum)."""
    from ouroboros.outcomes import derive_loop_outcome

    trace = {
        "tool_calls": [], "reasoning_notes": [],
        "review_runs": [{
            "aggregate_signal": "PASS",  # 2-of-3 PASS quorum
            "actors": [
                {"status": "ok", "signal": "PASS", "parsed": {"verdict": "PASS", "outcome_tier": "solved"}},
                {"status": "ok", "signal": "PASS", "parsed": {"verdict": "PASS", "outcome_tier": "solved"}},
                # Dissenting slot: degraded, pessimistic tier — must be ignored on a PASS run.
                {"status": "ok", "signal": "DEGRADED", "parsed": {"outcome_tier": "blocked_with_evidence"}},
            ],
        }],
    }
    out = derive_loop_outcome("done", {}, trace)
    assert out["outcome_axes"]["objective"]["status"] == "pass"
    assert out["outcome_axes"]["objective"]["outcome_tier"] == "solved"


def test_final_answer_extraction():
    from ouroboros.outcomes import derive_loop_outcome, extract_final_answer

    assert extract_final_answer("reasoning...\nFINAL ANSWER: 1.456") == "1.456"
    # Last marker wins; surrounding whitespace trimmed.
    assert extract_final_answer("FINAL ANSWER: draft\nmore...\n  FINAL ANSWER: cornstarch  ") == "cornstarch"
    assert extract_final_answer("no marker here") == ""

    outcome = derive_loop_outcome(
        "Computed the value.\nFINAL ANSWER: 42", {}, {"tool_calls": [], "reasoning_notes": []},
    )
    assert outcome["final_answer"] == "42"


def test_final_answer_rejects_internal_outcome_tier_tokens():
    """Structural invariant: snake_case outcome-tier ledger identifiers are never a
    deliverable (a v6.56.0 GAIA run shipped `FINAL ANSWER: blocked_with_evidence`
    verbatim after an acceptance downgrade). They count as missing so the marker
    nudge / salvage path can recover a real answer. `solved` stays extractable —
    it is an ordinary English word that can be a legitimate answer."""
    from ouroboros.outcomes import derive_loop_outcome, extract_final_answer

    assert extract_final_answer("FINAL ANSWER: blocked_with_evidence") == ""
    assert extract_final_answer("FINAL ANSWER:  Best_Effort ") == ""
    assert extract_final_answer("FINAL ANSWER: solved") == "solved"
    # A real answer that merely CONTAINS a tier word is untouched.
    assert extract_final_answer("FINAL ANSWER: best effort estimate") == "best effort estimate"

    outcome = derive_loop_outcome(
        "downgraded.\nFINAL ANSWER: blocked_with_evidence", {},
        {"tool_calls": [], "reasoning_notes": []},
    )
    assert outcome["final_answer"] == ""
    assert outcome["final_answer_missing_sentinel"] is True


def test_normalize_outcome_axes_preserves_best_effort_legacy():
    from ouroboros.outcomes import EXECUTION_BEST_EFFORT, normalize_outcome_axes

    axes = normalize_outcome_axes({"result_status": "best_effort", "reason_code": "round_limit"})
    assert axes["execution"]["status"] == EXECUTION_BEST_EFFORT


def test_normalize_outcome_axes_canonicalizes_partial_and_unknown_legacy():
    axes = normalize_outcome_axes({
        "status": "running",
        "artifact_status": "finalizing",
        "outcome_axes": {
            "objective": {"status": "pass", "source": "task_acceptance_review"},
        },
    })

    assert axes["lifecycle"]["status"] == "running"
    assert axes["artifacts"]["status"] == "finalizing"
    assert axes["execution"]["status"] == EXECUTION_OK
    assert axes["objective"]["status"] == "pass"
    assert axes["review"]["status"] == "skipped"

    preserved_artifacts = normalize_outcome_axes({
        "status": "completed",
        "outcome_axes": {"artifacts": {"status": "failed", "error_count": 1}},
    })
    assert preserved_artifacts["artifacts"]["status"] == "failed"
    assert preserved_artifacts["artifacts"]["error_count"] == 1

    explicit_artifacts = normalize_outcome_axes({
        "status": "completed",
        "artifact_bundle": {"status": "ready_no_changes"},
        "outcome_axes": {"artifacts": {"status": "failed"}},
    })
    assert explicit_artifacts["artifacts"]["status"] == "ready_no_changes"

    legacy = normalize_outcome_axes({"status": "completed", "result_status": "mystery"})
    assert legacy["execution"]["status"] == EXECUTION_DEGRADED
    assert legacy["execution"]["legacy_status"] == "mystery"

    cancelled = normalize_outcome_axes({"status": "cancelled"})
    assert cancelled["execution"]["status"] == "cancelled"
    assert cancelled["execution"]["reason_code"] == "cancelled"
    cancel_requested = normalize_outcome_axes({"status": "cancel_requested"})
    assert cancel_requested["execution"]["status"] == "cancelled"
    assert cancel_requested["execution"]["reason_code"] == "cancel_requested"
    duplicate = normalize_outcome_axes({"status": "rejected_duplicate"})
    assert duplicate["execution"]["status"] == EXECUTION_OK
    assert duplicate["execution"]["reason_code"] == "scheduler_duplicate_rejection"
    legacy_cancelled = normalize_outcome_axes({"status": "completed", "result_status": "cancelled"})
    assert legacy_cancelled["execution"]["status"] == "cancelled"

    forged = normalize_outcome_axes({
        "status": "completed",
        "outcome_axes": {"objective": {"status": "pass", "source": "manual"}},
    })
    assert forged["objective"]["status"] == OBJECTIVE_NOT_EVALUATED
    assert forged["objective"]["source"] == "none"
    assert forged["objective"]["ignored_status"] == "pass"

    recovered = derive_loop_outcome(
        "Created the file.",
        {"rounds": 3},
        {"tool_calls": [
            {
                "tool": "edit_text",
                "args": {"root": "user_files", "path": "Desktop/report.html"},
                "is_error": True,
                "status": "edit_text_blocked",
                "result": "⚠️ EDIT_TEXT_ERROR: old_str matched 0 times",
            },
            {
                "tool": "write_file",
                "args": {"root": "user_files", "path": "Desktop/report.html"},
                "is_error": False,
                "status": "ok",
                "artifact_registered": True,
                "result": "OK: wrote user_files:Desktop/report.html\nARTIFACT_OUTPUTS: registered user file -> artifact_store:report.html",
            },
        ]},
    )
    assert recovered["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert recovered["failure"] is None
    assert recovered["outcome_axes"]["execution"]["recoveries"][0]["status"] == "edit_text_blocked"
    assert recovered["outcome_axes"]["execution"]["recoveries"][0]["recovered_by_call_index"] == 2

    # T4 (v6.35.0): an unrecovered one-shot run_command non-zero exit is COSMETIC,
    # not a degraded execution. The error is preserved on the execution axis for
    # monitoring; since 09.11 (owner, A) a command the task went past is a quiet
    # leftover: no objective warning, the card keeps it in its details.
    cosmetic_shell = derive_loop_outcome(
        "Created another file.",
        {"rounds": 3},
        {"tool_calls": [
            {
                "tool": "run_command",
                "args": {"cmd": "python3 build_report.py", "outputs": ["report.html"]},
                "is_error": True,
                "status": "non_zero_exit",
                "result": "⚠️ SHELL_EXIT_ERROR: command exited with exit_code=1.",
            },
            {
                "tool": "write_file",
                "args": {"root": "user_files", "path": "Desktop/other.html"},
                "is_error": False,
                "status": "ok",
                "artifact_registered": True,
                "result": "OK: wrote user_files:Desktop/other.html\nARTIFACT_OUTPUTS: registered user file -> artifact_store:other.html",
            },
        ]},
    )
    assert cosmetic_shell["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert cosmetic_shell["failure"] is None
    assert cosmetic_shell["outcome_axes"]["execution"]["cosmetic_tool_errors"][0]["status"] == "non_zero_exit"
    assert cosmetic_shell["outcome_axes"]["execution"]["cosmetic_tool_errors"][0]["details_only"] is True
    assert "warning" not in cosmetic_shell["outcome_axes"]["objective"]

    cleanup_failure = derive_loop_outcome(
        "Done",
        {"rounds": 2},
        {
            "tool_calls": [],
            "verification_events": [{
                "kind": "services_stopped",
                "services": [{
                    "name": "devserver",
                    "artifact_output_failed": True,
                    "artifact_outputs": "⚠️ ARTIFACT_OUTPUT_ERROR:\n- missing output: report.html",
                }],
            }],
        },
    )
    assert cleanup_failure["outcome_axes"]["execution"]["status"] == EXECUTION_DEGRADED
    assert cleanup_failure["failure"]["kind"] == "verification"


def test_t4_cosmetic_partition_guards():
    # A genuine error keeps its unresolved classification and unreviewed warning.
    blocking = derive_loop_outcome(
        "Done",
        {"rounds": 2},
        {"tool_calls": [{
            "tool": "write_file",
            "args": {"root": "active_workspace", "path": "x.py"},
            "is_error": True,
            "status": "error",
            "result": "⚠️ unexpected write error",
        }]},
    )
    assert blocking["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert blocking["outcome_axes"]["execution"]["unresolved_tool_errors"][0]["status"] == "error"
    assert blocking["outcome_axes"]["objective"]["warning"] == "residual_tool_errors_without_review"

    # v6.57.0 (1.3): a POLICY refusal (`write_file_blocked`) is NOT degrading — it lands in
    # policy_denials telemetry (the runtime declined the write; the deliverable, if any, is
    # judged on the objective/review axis).
    policy_blocked = derive_loop_outcome(
        "Done",
        {"rounds": 2},
        {"tool_calls": [{
            "tool": "write_file",
            "args": {"root": "active_workspace", "path": "x.py"},
            "is_error": True,
            "status": "write_file_blocked",
            "result": "⚠️ WRITE_FILE_BLOCKED: protected path",
        }]},
    )
    assert policy_blocked["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert policy_blocked["outcome_axes"]["execution"]["policy_denials"][0]["status"] == "write_file_blocked"

    # A failed-then-rerun-IDENTICAL run_command is RECOVERED, not cosmetic.
    recovered = derive_loop_outcome(
        "Built it.",
        {"rounds": 2},
        {"tool_calls": [
            {"tool": "run_command", "args": {"cmd": "make build"}, "is_error": True,
             "status": "non_zero_exit", "result": "⚠️ SHELL_EXIT_ERROR: exit_code=1."},
            {"tool": "run_command", "args": {"cmd": "make build"}, "is_error": False,
             "status": "ok", "result": "ok"},
        ]},
    )
    assert recovered["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert not recovered["outcome_axes"]["execution"]["cosmetic_tool_errors"]
    assert recovered["outcome_axes"]["execution"]["recoveries"]
    assert "warning" not in recovered["outcome_axes"]["objective"]

    # The rerun that finished with a note about undeclared files is the same recovery: the note is
    # no failure. A record from when that note was a refusal, and a failed registration, are not.
    def rerun(**later):
        return derive_loop_outcome("Built it.", {"rounds": 2}, {"tool_calls": [
            {"tool": "run_command", "args": {"cmd": "make build"}, "is_error": True,
             "status": "non_zero_exit", "result": "⚠️ SHELL_EXIT_ERROR: exit_code=1."},
            {"tool": "run_command", "args": {"cmd": "make build"}, "result": "exit_code=0", **later},
        ]})["outcome_axes"]

    noted = rerun(is_error=False, status="artifact_output_undeclared")
    assert noted["execution"]["recoveries"] and "warning" not in noted["objective"]
    assert not rerun(is_error=True, status="artifact_output_undeclared")["execution"]["recoveries"]
    assert not rerun(is_error=True, status="artifact_output_error")["execution"]["recoveries"]
    # The mind's own digest of its calls marks that run as a success, and still names a typed ok
    # answer that applied nothing.
    from ouroboros.memory import _ok_answer_mark

    assert _ok_answer_mark("artifact_output_undeclared") == "✓" and _ok_answer_mark("inspection_required") != "✓"

    # When an acceptance review DID run, the residual warning is suppressed
    # (the review axis already judged "did it actually work?").
    reviewed = derive_loop_outcome(
        "Done",
        {"rounds": 2},
        {
            "tool_calls": [{
                "tool": "write_file", "args": {"path": "x.py"}, "is_error": True,
                "status": "error", "result": "⚠️ unexpected write error",  # loud without a review
            }],
            "review_runs": [{"aggregate_signal": "PASS"}],  # a review ran -> objective judged
            "review_decision": {"eligibility": "eligible", "trigger": "agent_called_tool_result"},
        },
    )
    assert reviewed["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert reviewed["outcome_axes"]["execution"]["unresolved_tool_errors"]
    assert "warning" not in reviewed["outcome_axes"]["objective"]


def test_signal_death_is_not_cosmetic_but_plain_exit_still_is():
    """A killed child remains unresolved, never cosmetic or silently clean.

    SIGKILL/OOM is an actual tool error even when a later answer is delivered.
    It stays visible in execution evidence and warns when no acceptance review
    judged the result. A plain non-zero exit remains cosmetic.
    """
    killed = derive_loop_outcome(
        "Done.",
        {"rounds": 2},
        {"tool_calls": [{
            "tool": "run_command",
            "args": {"cmd": ["node", "--version"]},
            "is_error": True,
            "status": "non_zero_exit",
            "exit_code": -9,
            "signal": "SIGKILL",
            "result": "⚠️ SHELL_EXIT_ERROR: command exited with exit_code=-9 (signal=SIGKILL, cwd=/x).",
        }]},
    )
    execution = killed["outcome_axes"]["execution"]
    assert execution["status"] == EXECUTION_OK
    assert execution["reason_code"] == "final_message"
    assert execution["failure"] is None
    assert execution["unresolved_tool_errors"][0]["signal"] == "SIGKILL"
    assert not execution["cosmetic_tool_errors"]
    # A signal-killed command is loud (D7): the install acted, so the card still warns.
    assert "details_only" not in execution["unresolved_tool_errors"][0]
    assert killed["outcome_axes"]["objective"]["warning"] == "residual_tool_errors_without_review"

    plain = derive_loop_outcome(
        "Done.",
        {"rounds": 2},
        {"tool_calls": [{
            "tool": "run_command",
            "args": {"cmd": ["find", "/nope"]},
            "is_error": True,
            "status": "non_zero_exit",
            "exit_code": 1,
            "result": "⚠️ SHELL_EXIT_ERROR: command exited with exit_code=1.",
        }]},
    )
    assert plain["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert plain["outcome_axes"]["execution"]["cosmetic_tool_errors"]


def test_cancel_panic_kill_never_reaches_user_verdict_as_tool_failure(tmp_path):
    """Q2-2=A MANDATORY pin: our OWN cancel/panic SIGKILL of a run_command child
    must never surface to the owner as a red `tool_failure` verdict.

    Why no leak exists (read from supervisor/task_lifecycle.cancel_task_custody
    + task_results._is_status_regression): cancellation custody claims the
    durable cancel intent, kills and JOINS the worker's whole process TREE (the
    run_command child dies WITH the worker, so the loop never observes the -9
    and cannot finalize over it), and only then writes the terminal `cancelled`
    result — which carries NO trace-derived axes. The panic sweep
    (shell.kill_all_tracked_subprocesses) rides server-wide teardown where the
    workers die too. The one remaining lane — a late worker write landing AFTER
    custody's terminal write — is closed by the sticky-terminal monotonic
    status guard. Both halves are pinned here at the outcomes level, and the
    kill path itself is EXECUTED (not argued from code reading) by the serial
    twin ``test_e2e_cancel_of_inflight_run_command_child_never_reads_as_tool_failure``
    in tests/test_cancel_intents_phase_a.py — custody kills a real worker tree
    with a live run_command stand-in child and the stored axis is cancelled.
    Because no false red leaks, the narrow active-cancel-intent classifier
    filter of Q2-2=A is deliberately NOT implemented (it is specified only IF
    a leak exists), and no new public status is introduced."""
    from ouroboros.task_results import load_task_result, write_task_result

    sigkill_trace = {"tool_calls": [{
        "tool": "run_command",
        "args": {"cmd": ["python3", "train.py"]},
        "is_error": True,
        "status": "non_zero_exit",
        "exit_code": -9,
        "signal": "SIGKILL",
        "result": "⚠️ SHELL_EXIT_ERROR: command exited with exit_code=-9 (signal=SIGKILL, cwd=/x).",
    }]}

    # 1) Custody's terminal write (shape mirrored from cancel_task_custody):
    #    status=cancelled, plain result text, no trace-derived axes.
    write_task_result(
        tmp_path, "t-cancel", "cancelled",
        result="Running task cancelled and worker terminated.",
    )
    stored = load_task_result(tmp_path, "t-cancel")
    axes = normalize_outcome_axes(stored)
    assert axes["execution"]["status"] == "cancelled"
    assert axes["execution"]["reason_code"] == "cancelled"
    assert "tool_failure" not in json.dumps(axes)

    # 2) A natural completion retains the signal death as unresolved evidence
    #    and discloses the unreviewed result without deriving execution failure.
    late = derive_loop_outcome("done", {}, sigkill_trace)
    assert late["outcome_axes"]["execution"]["status"] == EXECUTION_OK
    assert late["outcome_axes"]["execution"]["unresolved_tool_errors"][0]["signal"] == "SIGKILL"

    # 3) A LATE worker write carrying that completed outcome cannot clobber the
    #    cancelled verdict: terminal statuses are sticky (monotonic guard).
    write_task_result(
        tmp_path, "t-cancel", "completed",
        outcome_axes=late["outcome_axes"], result="late worker settle",
    )
    stored_after = load_task_result(tmp_path, "t-cancel")
    assert stored_after["status"] == "cancelled"
    assert "tool_failure" not in json.dumps(stored_after)


def test_tool_arg_sanitizer_uses_value_pattern_redactor():
    args = {
        "cmd": "curl -H 'Authorization: Bearer verylongbearertokenvalue1234567890' https://x",
        "script": "OPENROUTER_API_KEY=sk-or-thisisaverylongsecretvalue1234567890",
    }

    rendered = json.dumps(sanitize_tool_args_for_log("run_command", args))

    assert "verylongbearertokenvalue" not in rendered
    assert "sk-or-thisisaverylongsecret" not in rendered
    assert "***REDACTED***" in rendered


def test_latest_llm_response_text_finds_real_producer_manifests(tmp_path):
    """Glob<->producer coupling (scope-review finding): a REAL observability
    producer run must yield a manifest the kill-path salvage glob matches —
    if the producer naming ever changes, this breaks loudly instead of the
    salvage silently returning ''."""
    from ouroboros.llm_observability import chat_observed
    from ouroboros.observability import latest_llm_response_text, new_call_id, persist_call

    class _StubLLM:
        def chat(self, **_kwargs):
            return {"content": "real producer text"}, {"prompt_tokens": 1}

    # Producer 1: chat_observed (consciousness/deep-review/etc. lane).
    chat_observed(
        _StubLLM(), drive_root=tmp_path, task_id="t-real", call_type="llm_call",
        messages=[{"role": "user", "content": "hi"}], model="stub",
    )
    assert latest_llm_response_text(tmp_path, "t-real") == "real producer text"

    # Producer 2: the main-loop naming scheme (loop_llm_call.py builds
    # new_call_id("llm") then persists f"{llm_call_id}_response").
    llm_call_id = new_call_id("llm")
    persist_call(
        tmp_path, task_id="t-loop", call_id=f"{llm_call_id}_response",
        call_type="llm_response",
        payload={"message": {"content": "loop producer text"}, "usage": {}},
    )
    assert latest_llm_response_text(tmp_path, "t-loop") == "loop producer text"


def test_latest_llm_response_text_salvages_newest_assistant_text(tmp_path):
    """The supervisor kill path salvages the most recent persisted assistant
    content; empty responses are skipped, missing dirs return ""."""
    import time as _time

    from ouroboros.observability import latest_llm_response_text, persist_call

    assert latest_llm_response_text(tmp_path, "nope") == ""

    persist_call(
        tmp_path, task_id="t-salvage", call_id="llm_a_response", call_type="llm_response",
        payload={"message": {"content": "older progress"}, "usage": {}},
    )
    _time.sleep(0.02)
    persist_call(
        tmp_path, task_id="t-salvage", call_id="llm_b_response", call_type="llm_response",
        payload={"message": {"content": ""}, "usage": {}},  # empty: skipped
    )
    _time.sleep(0.02)
    persist_call(
        tmp_path, task_id="t-salvage", call_id="llm_c_response", call_type="llm_response",
        payload={"message": {"content": "newest real progress"}, "usage": {}},
    )

    assert latest_llm_response_text(tmp_path, "t-salvage") == "newest real progress"



def test_salvage_never_passes_off_an_older_text_while_the_newest_cannot_be_read(tmp_path, monkeypatch):
    """The newest response may hold the latest text even when its bytes cannot be located now
    (``EvidenceUnavailable``: the packs catalog cannot answer): the salvage stops there with nothing
    rather than presenting an older text as the last one; once the bytes can be read, the newest text
    is salvaged. Each read names the task, the reader's cost hint."""
    import json as _json
    import pathlib as _pathlib
    import time as _time

    from ouroboros import evidence_packs
    from ouroboros.observability import latest_llm_response_text, persist_call

    persist_call(
        tmp_path, task_id="t-unknown", call_id="llm_a_response", call_type="llm_response",
        payload={"message": {"content": "older progress"}, "usage": {}},
    )
    _time.sleep(0.02)
    newest = persist_call(
        tmp_path, task_id="t-unknown", call_id="llm_b_response", call_type="llm_response",
        payload={"message": {"content": "newest real progress"}, "usage": {}},
    )
    manifest = _json.loads(_pathlib.Path(newest["manifest_ref"]["path"]).read_text(encoding="utf-8"))
    digest, real, tasks = manifest["full_payload_ref"]["sha256"], evidence_packs.blob_bytes, []

    def unlocatable(root, ref, **kwargs):
        tasks.append(kwargs.get("task_id"))
        if ref.get("sha256") == digest:
            raise evidence_packs.EvidenceUnavailable(
                "evidence_unavailable: the packs catalog cannot answer now", reason="busy")
        return real(root, ref, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(evidence_packs, "blob_bytes", unlocatable)
        assert latest_llm_response_text(tmp_path, "t-unknown") == ""
    assert tasks == ["t-unknown"], tasks  # stopped at the newest; its task named
    assert latest_llm_response_text(tmp_path, "t-unknown") == "newest real progress"

def test_latest_llm_response_text_strips_trailing_protocol_object(tmp_path):
    """Salvage lockstep with the loop's trailing-object parse: a body of prose
    plus a trailing delivery-control object salvages the PROSE only; a body
    that is entirely the protocol object stays suppressed (skipped); an object
    quoted mid-prose passes through untouched."""
    import time as _time

    from ouroboros.observability import latest_llm_response_text, persist_call

    persist_call(
        tmp_path, task_id="t-strip", call_id="llm_a_response", call_type="llm_response",
        payload={"message": {"content": "older real text"}, "usage": {}},
    )
    _time.sleep(0.02)
    persist_call(
        tmp_path, task_id="t-strip", call_id="llm_b_response", call_type="llm_response",
        payload={
            "message": {
                "content": 'Final summary for the owner.\n\n{"delivery_control": "keep"}',
            },
            "usage": {},
        },
    )
    assert latest_llm_response_text(tmp_path, "t-strip") == "Final summary for the owner."

    # Entirely-protocol body: suppressed, salvage reaches the older real text.
    persist_call(
        tmp_path, task_id="t-whole", call_id="llm_a_response", call_type="llm_response",
        payload={"message": {"content": "older real text"}, "usage": {}},
    )
    _time.sleep(0.02)
    persist_call(
        tmp_path, task_id="t-whole", call_id="llm_b_response", call_type="llm_response",
        payload={"message": {"content": '{"delivery_control": "keep"}'}, "usage": {}},
    )
    assert latest_llm_response_text(tmp_path, "t-whole") == "older real text"

    # Object with prose AFTER it is quoted material, not a directive.
    quoted = 'the contract wants {"delivery_control": "keep"} as the reply'
    persist_call(
        tmp_path, task_id="t-quoted", call_id="llm_a_response", call_type="llm_response",
        payload={"message": {"content": quoted}, "usage": {}},
    )
    assert latest_llm_response_text(tmp_path, "t-quoted") == quoted


def test_latest_llm_response_text_scans_past_many_empty_tool_rounds(tmp_path):
    """Long tool-driven tasks have dozens of newest empty-content responses;
    the salvage must scan past ALL of them to the older real text."""
    import os as _os
    import pathlib

    from ouroboros.observability import latest_llm_response_text, persist_call

    ref = persist_call(
        tmp_path, task_id="t-deep", call_id="llm_000_response", call_type="llm_response",
        payload={"message": {"content": "the real early answer"}, "usage": {}},
    )
    base = pathlib.Path(str(ref["manifest_ref"]["path"])).parent / "llm_000_response.json"
    _os.utime(base, (1_000_000, 1_000_000))  # oldest
    for idx in range(30):
        r = persist_call(
            tmp_path, task_id="t-deep", call_id=f"llm_{idx + 1:03d}_response", call_type="llm_response",
            payload={"message": {"content": "", "tool_calls": [{"id": f"c{idx}"}]}, "usage": {}},
        )
        p = pathlib.Path(str(r["manifest_ref"]["path"]))
        _os.utime(p, (2_000_000 + idx, 2_000_000 + idx))  # all newer

    assert latest_llm_response_text(tmp_path, "t-deep") == "the real early answer"


def test_supervisor_task_drive_resolution_prefers_child_drive(tmp_path, monkeypatch):
    """finalize_now controls and kill-salvage must target the task's ACTIVE
    drive: child drive for forked/workspace tasks, canonical otherwise."""
    from supervisor import queue as queue_mod

    monkeypatch.setattr(queue_mod, "DRIVE_ROOT", str(tmp_path))

    child = tmp_path / "state" / "headless_tasks" / "t1" / "data"
    assert queue_mod._task_drive_for_task({"child_drive_root": str(child)}, "t1") == child
    assert queue_mod._task_drive_for_task({"drive_root": str(child)}, "t1") == child

    # No in-memory fields: falls back to the durable task result record.
    from ouroboros.task_results import write_task_result
    write_task_result(tmp_path, "t2", "running", child_drive_root=str(child))
    assert queue_mod._task_drive_for_task({}, "t2") == child

    # Nothing anywhere: canonical drive.
    assert queue_mod._task_drive_for_task({}, "t3") == tmp_path


def test_kill_salvage_truncation_carries_omission_note():
    """Salvaged text entering the durable terminal result must use the
    explicit OMISSION NOTE helper, never silent clipping."""
    from ouroboros.utils import truncate_review_artifact

    long_text = "x" * 5000
    out = truncate_review_artifact(long_text, 4000)
    assert "OMISSION NOTE" in out
    assert "original length 5000" in out


def test_loop_outcome_trace_refs_include_llm_and_tool_refs():
    outcome = derive_loop_outcome(
        "done",
        {
            "execution_id": "exec_1",
            "rounds": 1,
            "llm_call_refs": [{
                "llm_call_id": "llm_1",
                "round_id": "exec_1:round:1",
                "request_ref": {"path": "req"},
                "response_ref": {"path": "resp"},
            }],
        },
        {
            "tool_calls": [{
                "trace_ref": {
                    "call_id": "tool_1",
                    "manifest_ref": {"path": "tool"},
                    "redacted_projection_ref": {"path": "redacted"},
                }
            }]
        },
    )

    refs = outcome["trace_refs"]
    assert refs["execution_id"] == "exec_1"
    assert refs["llm_call_refs"][0]["llm_call_id"] == "llm_1"
    assert refs["tool_call_refs"][0]["call_id"] == "tool_1"


def test_artifact_bundle_and_large_verification_ledger_artifact(tmp_path):
    patch_path = tmp_path / "fix.patch"
    patch_path.write_text("diff", encoding="utf-8")
    bundle = artifact_bundle_from_result({
        "artifact_status": "ready",
        "artifacts": [{"kind": "patch", "name": "fix.patch", "path": str(patch_path), "size": 4, "sha256": "abcd"}],
    })
    assert bundle["status"] == "ready"
    assert bundle["artifacts"][0]["kind"] == "patch"

    mixed = artifact_bundle_from_result({
        "artifact_status": "failed",
        "artifact_error": "patch failed",
        "artifacts": [{"kind": "verification_ledger", "name": "verification_ledger.json", "path": "/tmp/ledger"}],
    })
    assert mixed["status"] == "failed"
    assert mixed["artifacts"][0]["status"] == "missing"

    preserved_axis = artifact_bundle_from_result({
        "outcome_axes": {"artifacts": {"status": "failed", "error_count": 1}},
    })
    assert preserved_axis["status"] == "failed"

    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(
        tmp_path,
        "task-preserve-axis",
        "running",
        outcome_axes={"artifacts": {"status": "failed", "error_count": 1}},
    )
    _store_task_result(
        SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path),
        {"id": "task-preserve-axis", "type": "task", "text": "store result"},
        "done",
        {"rounds": 1, "cost": 0},
        {"tool_calls": [], "reasoning_notes": []},
        review_evidence={},
    )
    stored = load_task_result(tmp_path, "task-preserve-axis")
    assert stored["artifact_bundle"]["status"] == "failed"
    assert stored["outcome_axes"]["artifacts"]["status"] == "failed"
    assert stored["outcome_axes"]["artifacts"]["error_count"] == 1

    ledger = {"schema_version": 1, "created_at": "now", "task_id": "task-1", "entries": [{"x": "y" * 200}]}
    refs = maybe_write_verification_artifact(tmp_path, "task-1", ledger, threshold_chars=20)
    assert refs["inline"]["omitted_to_artifact"] is True
    artifact = refs["artifact"]
    assert artifact["status"] == "ready"
    assert artifact["path"].endswith("verification_ledger.json")
    assert os.path.exists(artifact["path"])

    refreshed = refresh_verification_ledger_artifacts(
        {
            "schema_version": 2,
            "outcome_axes": {"objective": {"status": OBJECTIVE_NOT_EVALUATED, "source": "none"}},
            "entries": [
                {"kind": "objective_outcome", "status": OBJECTIVE_NOT_EVALUATED},
                {"kind": "task_contract", "status": "draft"},
            ],
        },
        {"status": "ready_with_changes", "artifacts": [], "errors": []},
    )
    assert refreshed["outcome_axes"]["artifacts"]["status"] == "ready_with_changes"
    assert refreshed["summary"]["has_failures"] is False

    long_objective = "preserve " + ("full objective " * 80)
    ledger = build_verification_ledger(
        task={
            "id": "task-contract",
            "task_contract": {
                "status": "draft",
                "objective": long_objective,
                "expected_output": "full expected output",
            },
        },
        loop_outcome={"outcome_axes": normalize_outcome_axes({})},
        llm_trace={},
        artifact_bundle={"status": "not_applicable", "artifacts": [], "errors": []},
    )
    contract_entry = next(item for item in ledger["entries"] if item.get("kind") == "task_contract")
    assert contract_entry["status"] == "recorded"
    assert contract_entry["contract_status"] == "draft"
    assert contract_entry["objective"] == long_objective
    assert ledger["summary"]["has_failures"] is False


def _ledger_with_receipt_status(status: str) -> dict:
    """A minimal v2 ledger whose only entry is a verification_receipt of the given status."""
    return {
        "schema_version": 2,
        "outcome_axes": {"objective": {"status": OBJECTIVE_NOT_EVALUATED, "source": "none"}},
        "entries": [{"kind": "verification_receipt", "status": status}],
    }


def test_has_failures_false_for_observed_receipt():
    # A successful artifact_observation grounding (status=observed) must NOT read as a
    # ledger failure (regression: observed was missing from the success allow-list).
    refreshed = refresh_verification_ledger_artifacts(
        _ledger_with_receipt_status("observed"),
        {"status": "ready", "artifacts": [], "errors": []},
    )
    assert refreshed["summary"]["has_failures"] is False


def test_has_failures_false_for_declared_receipt():
    # An honest no_visible_machine_contract declaration (status=declared) is a SUCCESS
    # grounding and must NOT read as a ledger failure.
    refreshed = refresh_verification_ledger_artifacts(
        _ledger_with_receipt_status("declared"),
        {"status": "ready", "artifacts": [], "errors": []},
    )
    assert refreshed["summary"]["has_failures"] is False


def test_has_failures_true_for_failed_receipt():
    # Sanity: the fix must NOT over-suppress — a real verify_and_record fail still flags.
    refreshed = refresh_verification_ledger_artifacts(
        _ledger_with_receipt_status("fail"),
        {"status": "ready", "artifacts": [], "errors": []},
    )
    assert refreshed["summary"]["has_failures"] is True


def test_a_plain_step_refusal_is_no_ledger_failure_while_an_independent_error_stays_one():
    """Build and refresh preserve the recorded status and only classify the non-error refusal as a control."""
    refused = {"tool": "ext_send_parts", "status": "blocked", "is_error": True,
               "tool_result_code": "OWNER_OPERATION_REFUSED",
               "tool_result_meta": {"refused_step": True, "control_reason": "cancelled",
                                    "physical_dispatch": True}}
    failed = {"tool": "ext_send_parts", "status": "extension_error", "is_error": True,
              "tool_result_code": "EXTENSION_ERROR",
              "tool_result_meta": {"refused_step": True, "control_reason": "cancelled"}}
    plain_blocked = {"tool": "ext_send_parts", "status": "blocked", "is_error": True}

    def ledger_for(*calls):
        built = build_verification_ledger(task={}, loop_outcome={"outcome_axes": {}},
                                          llm_trace={"tool_calls": list(calls)}, artifact_bundle={})
        refreshed = refresh_verification_ledger_artifacts(
            built, {"status": "ready", "artifacts": [], "errors": []})
        assert refreshed["summary"]["has_failures"] == built["summary"]["has_failures"]
        return built

    led = ledger_for(refused)
    entry = next(item for item in led["entries"] if item.get("kind") == "tool_call")
    assert entry["status"] == "blocked"
    assert entry["tool_result_meta"] == {"refused_step": True, "control_reason": "cancelled"}
    assert led["summary"]["has_failures"] is False

    failed_led = ledger_for(failed)
    failed_entry = next(item for item in failed_led["entries"] if item.get("kind") == "tool_call")
    assert failed_entry["status"] == "extension_error" and failed_entry["tool_result_meta"]["refused_step"] is True
    assert failed_led["summary"]["has_failures"] is True
    assert ledger_for(refused, plain_blocked)["summary"]["has_failures"] is True
    assert ledger_for({**failed, "status": "timeout", "tool_result_code": "EXTENSION_TIMEOUT"})["summary"]["has_failures"] is True
    assert ledger_for({**failed, "status": "tool_reported_failure", "tool_result_code": "TOOL_REPORTED_FAILURE"})["summary"]["has_failures"] is False


def test_omitted_ledger_stub_keeps_the_real_summary_across_artifact_finalization(tmp_path):
    """A ledger above the inline threshold rides as a stub with no entries.

    Artifact finalization rebuilt the ledger FROM that stub, so a task whose
    real ledger held nine entries and a failing verification receipt was
    rewritten to "0 entries / no failures / execution ok" on the record the
    owner and the parent read — the stub is a projection of the artifact file,
    never a source. The stub's summary is now computed in memory from the
    complete file, whose captured bytes and identity stay as recorded (#2472).
    """
    from hashlib import sha256

    from tests._headless_cli_shared import _init_repo_with_file

    from ouroboros import headless
    from ouroboros.task_results import STATUS_COMPLETED, load_task_result, write_task_result

    parent = tmp_path / "data"
    parent.mkdir()
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    task_id = "stubledger"
    ledger = {
        "schema_version": 2, "created_at": "now", "task_id": task_id,
        "entries": [{"kind": "verification_receipt", "status": "fail", "detail": "x" * 1600}]
        + [{"kind": "objective_outcome", "status": "not_evaluated", "detail": "y" * 1600} for _ in range(8)],
        "summary": {"entry_count": 9, "has_failures": True},
    }
    refs = maybe_write_verification_artifact(parent, task_id, ledger)
    assert refs["artifact"] is not None, "the fixture must exceed the inline threshold"
    assert refs["inline"]["omitted_to_artifact"] is True
    assert "entries" not in refs["inline"]

    write_task_result(
        parent, task_id, STATUS_COMPLETED, result="done",
        verification_ledger=refs["inline"], artifacts=[refs["artifact"]],
        artifact_status="ready",
        outcome_axes={"lifecycle": {"status": STATUS_COMPLETED}, "execution": {"status": EXECUTION_OK}},
    )

    captured = pathlib.Path(refs["artifact"]["path"]).read_bytes()
    for run in ("first", "second"):
        headless.finalize_task_artifacts(parent, {"id": task_id, "workspace_root": str(repo)})
        stored = load_task_result(parent, task_id)
        stub = stored["verification_ledger"]
        assert stub["omitted_to_artifact"] is True, run
        assert "entries" not in stub, run
        assert "outcome_axes" not in stub, run
        assert stub["summary"]["entry_count"] == 9, run
        assert stub["summary"]["has_failures"] is True, run

        ledger_item = next(
            item for item in stored["artifact_bundle"]["artifacts"]
            if item.get("kind") == "verification_ledger"
        )
        data = pathlib.Path(ledger_item["path"]).read_bytes()
        assert data == captured and stub["summary_source_sha256"] == refs["artifact"]["sha256"], run
        assert ledger_item["size"] == len(data), run
        assert ledger_item["sha256"] == sha256(data).hexdigest(), run
        on_disk = json.loads(data.decode("utf-8"))
        assert on_disk["summary"]["entry_count"] == 9, run
        assert on_disk["summary"]["has_failures"] is True, run


def test_refreshing_an_omitted_ledger_stub_is_an_identity():
    stub = {
        "schema_version": 1, "created_at": "now", "task_id": "t",
        "summary": {"entry_count": 9, "has_failures": True}, "omitted_to_artifact": True,
    }
    for status in ("ready", "ready_with_changes", "failed", "pending", "missing"):
        assert refresh_verification_ledger_artifacts(
            dict(stub), {"status": status, "artifacts": [], "errors": []},
        ) == stub


def test_task_exception_publishes_the_loop_s_accumulated_evidence(monkeypatch, tmp_path):
    """The outer agent catch owns the terminal projection, not the evidence.

    A lifecycle failure after real rounds must publish the loop's accumulated
    trace and usage — never a ``0 calls`` projection built from the untouched
    pre-loop defaults — and must not call an internal error a provider failure.
    """
    from ouroboros import agent as agent_module
    from ouroboros import agent_task_pipeline
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.task_results import STATUS_FAILED, load_task_result

    repo, drive = tmp_path / "repo", tmp_path / "drive"
    repo.mkdir()
    drive.mkdir()
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(agent_module, "build_llm_messages", lambda **_kwargs: ([], {}))
    # The durable result is written before post-task cognition starts; the
    # reflection thread is not this seam's subject.
    monkeypatch.setattr(
        agent_task_pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)

    def die_after_real_work(**_kwargs):
        # Exactly what ``run_llm_loop`` attaches on an unexpected exit: the SAME
        # in-memory accumulators the loop was filling.
        exc = RuntimeError("owner wait refused a terminal continuation")
        exc._ouroboros_loop_usage = {
            "rounds": 7, "prompt_tokens": 4321, "completion_tokens": 210,
            "execution_id": "exec_lifecycle_failure",
        }
        exc._ouroboros_loop_trace = {
            "reasoning_notes": ["planned the edit"],
            "tool_calls": [{
                "tool": "write_file", "tool_call_id": "call-1", "result": "ok",
                "trace_ref": {"call_id": "tool_write_file_1"},
            }],
        }
        raise exc

    monkeypatch.setattr(agent_module, "run_llm_loop", die_after_real_work)
    agent = OuroborosAgent(Env(repo_dir=repo, drive_root=drive))
    events = agent._handle_task_scoped({
        "id": "lifecycle-fail", "type": "task", "chat_id": 1, "text": "do it",
        "drive_root": str(drive), "budget_drive_root": str(drive),
    })

    stored = load_task_result(drive, "lifecycle-fail")
    assert stored["status"] == STATUS_FAILED
    assert stored["reason_code"] == "task_exception"
    # The published trace counts the call that really happened.
    assert stored["trace_summary"].startswith("## Tool trace (1 calls")
    assert stored["trace_refs"]["execution_id"] == "exec_lifecycle_failure"
    assert [ref["call_id"] for ref in stored["trace_refs"]["tool_call_refs"]] == [
        "tool_write_file_1"]
    # The loop's own tally rides the honest loop plane; an internal lifecycle
    # error is a runtime failure, not a provider one.
    assert stored["loop_outcome"]["usage"]["total_rounds"] == 7
    assert stored["loop_outcome"]["usage"]["prompt_tokens"] == 4321
    assert stored["loop_outcome"]["usage"]["completion_tokens"] == 210
    execution = stored["outcome_axes"]["execution"]
    assert execution["status"] == EXECUTION_INFRA_FAILED
    assert execution["failure"] == {"kind": "runtime", "reason_code": "task_exception"}
    # The original exception stays the evidence of what failed.
    assert "RuntimeError: owner wait refused a terminal continuation" in stored["result"]
    error_events = [
        json.loads(line)
        for line in (drive / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    task_error = next(row for row in error_events if row.get("type") == "task_error")
    assert "owner wait refused a terminal continuation" in task_error["error"]
    assert "die_after_real_work" in task_error["traceback"]
    assert any(event.get("type") == "task_done" for event in events)


def test_a_call_manifest_takes_no_install_wide_lock_and_waits_for_no_holder(tmp_path, monkeypatch):
    """A model call's records, a request view and a plain record alike, publish their manifests without taking
    any lock under ``state/``: the only lock files their writes create are their own task's call container's,
    while a lock this test takes under ``state/`` is seen. A holder of the lock older bodies took around each
    manifest (``state/packs_publication.lock``) holds no manifest back."""
    import os

    from ouroboros import observability, store

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    assert "llm_request" in observability.SHARED_ELEMENT_CALL_TYPES  # a request view: its parts are blobs of their own
    created, real_open = [], os.open

    def opening(path, flags, *args, **kwargs):
        if flags & os.O_EXCL and str(path).endswith(".lock"):
            created.append(pathlib.Path(path).resolve())
        return real_open(path, flags, *args, **kwargs)

    def records():
        for call_type in ("llm_request", "tool_call"):
            observability.persist_call(root, task_id="t1", call_id=f"{call_type}_1", call_type=call_type,
                                       payload={"messages": [{"role": "user", "content": f"{call_type} turn " * 40}]})

    monkeypatch.setattr(os, "open", opening)
    records()
    container = (root / "observability" / "call_containers").resolve()
    assert all(path.parent == container and path.name.startswith("t1.sqlite") for path in created), created
    with store.name_lock(root, "probe.lock", timeout_sec=5):
        pass
    assert created[-1] == (root / "state" / "probe.lock").resolve()  # a lock taken under state/ is seen
    monkeypatch.setattr(os, "open", real_open)
    with store.name_lock(root, "packs_publication.lock", timeout_sec=5):
        ref = observability.write_call_manifest(root, task_id="t1", call_id="held", manifest={"call_type": "tool_call"})
    assert pathlib.Path(ref["path"]).exists()
