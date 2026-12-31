"""The settings READ path: one normalization, applied by every reader.

A settings document on disk is written by whatever release the owner last used, so
reading one starts by translating it into today's vocabulary: coerce every known key
to its declared type, fold the deprecated per-subsystem retention keys into the
unified one, seed the shared review-cycle cap from the retired acceptance-pass count,
drop the keys a release retired, promote the renamed model slots, and repair secret
placeholders. Every one of those steps exists to PRESERVE an owner customization
written under a former key.

That normalization used to live inside `load_settings`. `_owner_read_settings_raw` —
the reader behind every owner endpoint, and at the time behind the context-fit route
resolver too — merged the shipped defaults over the RAW document instead and got none
of it. On its own that was a wrong read; combined with the read-modify-write those
endpoints perform it was destructive, because the defaults the merge invented were
written back as if the owner had chosen them, and the migration that would have rescued
the legacy value then found the new key already present and left it alone. Forever.

`config.normalize_settings_raw` is now that step, and every reader applies it: the
loader, the owner reader (through the loader's verified read primitive, so a pinned
snapshot that changed refuses both), and the Colab re-run over the Drive document. It
carries the VOCABULARY normalization only; the context-fit route resolver reads the
provider-normalized EFFECTIVE document — the route the loop runs — not the owner-raw
one. These tests pin the golden it must keep producing, the property that lets a
locked read-modify-write apply it on every save (idempotence), the fact that a read
writes nothing, the one serializer's bytes on disk from every writer in the tree's
closed inventory (`tests._shared.SETTINGS_WRITERS`; the inventory itself is closed by
the whole-tree tripwire in tests/test_runtime_mode_elevation.py over the same list), and
the inventory of the owner endpoints that read — closed over the two modules that own
the owner write seam, which is where an endpoint could grow a second reader;
`gateway/onboarding.py` calls the same reader for its preview, legitimately and through
the same seam.
"""

from __future__ import annotations

import json
import pathlib

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from tests._shared import SETTINGS_WRITERS, calls_function
from tests._governance_docs_shared import architecture_text

# One owner-authored document, written entirely under keys a release renamed or
# retired. Every value differs from both its legacy default and its current one,
# so nothing here can be mistaken for "the shipped value".
LEGACY_OWNER_DOCUMENT = {
    "TOTAL_BUDGET": 77.0,
    "OUROBOROS_MODEL_CODE": "owner/heavy-choice",
    "OUROBOROS_VISION_MODEL": "owner/vision-choice",
    "OUROBOROS_MODEL_FALLBACK": "owner/fallback-choice",
    "USE_LOCAL_CODE": True,
    "OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS": 30,
    "OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES": 3,
    "OUROBOROS_SUBAGENT_CAPABILITY_DEPTH_LIMIT": 1,
}

# key -> the value the READ path must produce for the document above.
MIGRATED_OWNER_VALUES = {
    "OUROBOROS_MODEL_HEAVY": "owner/heavy-choice",
    "OUROBOROS_MODEL_VISION": "owner/vision-choice",
    "OUROBOROS_MODEL_FALLBACKS": "owner/fallback-choice",
    "USE_LOCAL_HEAVY": True,
    "OUROBOROS_GC_RETENTION_DAYS": 30,
    # cycles = passes + 1: the retired acceptance-pass count seeds the shared cap.
    "OUROBOROS_REVIEW_MAX_CYCLES": "4",
}

RETIRED_GHOST = "OUROBOROS_SUBAGENT_CAPABILITY_DEPTH_LIMIT"

# The document's keys a release RENAMED (as opposed to retired): every one must be
# gone from a normalized read, its value promoted to the key above.
RENAMED_LEGACY_KEYS = ("OUROBOROS_MODEL_CODE", "OUROBOROS_VISION_MODEL", "OUROBOROS_MODEL_FALLBACK",
                       "USE_LOCAL_CODE", "OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS",
                       "OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES")


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """A real settings file nobody else shares, with the ratchet env neutralised."""
    from ouroboros import config as cfg

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings_path = data_dir / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path, raising=True)
    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACK", raising=False)
    cfg.reset_runtime_mode_baseline_for_tests()
    yield settings_path
    cfg.reset_runtime_mode_baseline_for_tests()


def _seed(settings_path: pathlib.Path, document: dict) -> None:
    settings_path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def _owner_app(handler_name: str, route: str, drive_root: pathlib.Path) -> Starlette:
    from ouroboros.gateway import settings as settings_mod

    app = Starlette(routes=[
        Route(route, endpoint=getattr(settings_mod, handler_name), methods=["POST"])])
    app.state.drive_root = drive_root
    return app


def test_load_settings_migrates_every_renamed_key_and_drops_the_retired_one(isolated_settings):
    """The golden the seam must keep producing: the raw-stage migrations, in the
    order that makes each of them work — the retired acceptance-pass count seeds the
    review-cycle cap BEFORE the retired purge drops it, and the purge runs BEFORE the
    slot rename so a retired spelling is never promoted into a live key."""
    from ouroboros import config as cfg

    _seed(isolated_settings, LEGACY_OWNER_DOCUMENT)
    loaded = cfg.load_settings()

    for key, expected in MIGRATED_OWNER_VALUES.items():
        assert loaded[key] == expected, key
    for legacy in RENAMED_LEGACY_KEYS:
        assert legacy not in loaded, f"{legacy} survived its rename"
    assert RETIRED_GHOST not in loaded, "a retired key is still served to consumers"
    assert loaded["TOTAL_BUDGET"] == 77.0


def test_load_settings_coerces_declared_types_before_the_defaults_merge(isolated_settings):
    """The coercion half of the same stage: strings off disk reach consumers as the
    type the default declares, and a value that cannot be coerced falls back."""
    from ouroboros import config as cfg

    _seed(isolated_settings, {
        "OUROBOROS_MAX_WORKERS": "12",
        "TOTAL_BUDGET": "40.5",
        "MCP_ENABLED": "yes",
        "OUROBOROS_RUNTIME_MODE": "PRO",
        "OUROBOROS_SKILLS_REPO_PATH": "  ",
        "MCP_SERVERS": '[{"name": "one"}]',
        "OUROBOROS_TOOL_TIMEOUT_SEC": "not a number",
    })
    loaded = cfg.load_settings()

    assert loaded["OUROBOROS_MAX_WORKERS"] == 12
    assert loaded["TOTAL_BUDGET"] == 40.5
    assert loaded["MCP_ENABLED"] is True
    assert loaded["OUROBOROS_RUNTIME_MODE"] == "pro"
    assert loaded["OUROBOROS_SKILLS_REPO_PATH"] == ""
    assert loaded["MCP_SERVERS"] == [{"name": "one"}]
    assert loaded["OUROBOROS_TOOL_TIMEOUT_SEC"] == 600


def test_reading_settings_writes_nothing_to_disk(isolated_settings):
    """A read is a read on both readers: same bytes, same mtime, no lock left behind."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw

    _seed(isolated_settings, {**LEGACY_OWNER_DOCUMENT, "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"})
    before = isolated_settings.read_bytes()
    before_mtime = isolated_settings.stat().st_mtime_ns

    for _ in range(3):
        cfg.load_settings()
        cfg.load_settings_lock_held(_settings_lock_held=False)
        _owner_read_settings_raw()

    assert isolated_settings.read_bytes() == before
    assert isolated_settings.stat().st_mtime_ns == before_mtime
    assert not pathlib.Path(str(isolated_settings) + ".lock").exists()


def test_the_one_read_that_writes_is_the_migrating_context_compatibility_read(isolated_settings):
    """The single, deliberate exception, pinned rather than assumed.

    A document that carries a context mode WITHOUT the false provenance marker is
    ambiguous for the BIBLE P3 scope gate, and the one-window compatibility migration
    resolves it by writing the canonical pair back — under the settings lock, through
    the live-data guard. Only `load_settings(migrate=True)` (the boot, onboarding
    completion) does that: it performs exactly ONE write and is stable from then on. An
    ordinary `load_settings` and `_owner_read_settings_raw` perform NONE: a read is a read.

    This is easy to miss because a fixture whose document has no context keys makes any
    "a read writes nothing" assertion pass vacuously — which is how a live settings file
    got rewritten by what looked like a read-only smoke."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw

    ambiguous = {"TOTAL_BUDGET": 10.0, "OUROBOROS_CONTEXT_MODE": "low"}

    _seed(isolated_settings, ambiguous)
    before = isolated_settings.read_bytes()
    for _ in range(3):
        _owner_read_settings_raw()
    assert isolated_settings.read_bytes() == before, "an owner read migrated the file"
    assert cfg.load_settings()["OUROBOROS_CONTEXT_MODE"] == "max"
    assert isolated_settings.read_bytes() == before, "an ordinary read migrated the file"

    settings = cfg.load_settings(migrate=True)
    after_first = isolated_settings.read_bytes()
    assert after_first != before, "the compatibility migration did not converge"
    stored = json.loads(after_first.decode("utf-8"))
    assert stored["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] == "false"
    assert stored["OUROBOROS_CONTEXT_MODE"] == "max", "ambiguous Low is not owner Low"
    assert stored["TOTAL_BUDGET"] == 10.0, "the migration rewrote more than the pair"
    assert settings["OUROBOROS_CONTEXT_MODE"] == "max"

    for _ in range(3):
        cfg.load_settings(migrate=True)
    assert isolated_settings.read_bytes() == after_first, "the migration is not idempotent"


@pytest.mark.parametrize("as_text", [False, True])
def test_locked_boot_keeps_legacy_tier_spelling_until_a_save(isolated_settings, monkeypatch, as_text):
    import hashlib
    from ouroboros import config, projects_registry, provider_connections, settings_integrity
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, MODEL_PROCESSING_PREFERENCES_KEY as tiers
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY as legacy, normalize_model_role_options
    from ouroboros.safety_config import SAFETY_RECHECK_PROCESSING_KEY as second

    chat = "OUROBOROS_MAIN_CHAT_PROCESSING"
    rows = {**dict.fromkeys(MODEL_ROLE_SETTINGS, "fast"), "fallback": ["fast", "", "economy", "fast", "standard"]}
    old = {tiers: json.dumps(rows, sort_keys=True, separators=(",", ":")) if as_text else rows,
           legacy: "fast", chat: "fast", second: "fast", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
           "UNRELATED": ["a", None, "fast"]}
    _seed(isolated_settings, old)
    before = isolated_settings.read_bytes()
    monkeypatch.setattr(projects_registry, "_load", lambda *a, **kw: pytest.fail("Tier storage read the room registry"))
    first = config.load_settings(strict=True)
    with monkeypatch.context() as pinned:
        pinned.setenv(config.SETTINGS_INTEGRITY_ENV, hashlib.sha256(before).hexdigest())
        assert config.load_settings(strict=True, migrate=True) == first
    assert isolated_settings.read_bytes() == before

    assert config.load_settings(strict=True, migrate=True) == first
    assert isolated_settings.read_bytes() == before

    config.save_settings({**old, "TOTAL_BUDGET": 23})
    disk = json.loads(isolated_settings.read_bytes())
    prior, _ = normalize_model_role_options(tiers, disk[tiers])
    assert prior == {**dict.fromkeys(MODEL_ROLE_SETTINGS, ""), "fallback": ["", "", "economy", "", "standard"]}
    assert all(disk[key] is None for key in (legacy, chat, second))
    assert disk["UNRELATED"] == old["UNRELATED"] and "_role_acceleration" not in first
    logical = {**old, tiers: json.dumps(rows, sort_keys=True, separators=(",", ":")), "TOTAL_BUDGET": 23}
    assert settings_integrity.read_settings_json_strict(isolated_settings) == logical
    assert settings_integrity.read_settings_json_verified(isolated_settings) == logical
    assert config.settings_of_document(disk) == config.settings_of_document(logical)
    assert config.coerce_settings_raw(disk) == config.coerce_settings_raw(logical)
    stamp = provider_connections.settings_snapshot()
    assert not provider_connections.recorded_role_fast(stamp)
    assert config.load_settings(migrate=True) == config.settings_of_document(logical)
    assert provider_connections.settings_snapshot() == stamp


def test_other_boot_migrations_keep_mixed_tier_spelling_without_authorizing_fast(isolated_settings):
    from ouroboros import config
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, send_processing_options

    model = "claudexor::codex=fixture"
    raw = {"OUROBOROS_MODEL": model, tiers: {"main": "fast", "light": None},
           "_role_acceleration": {"light": "fast"}, "OUROBOROS_CONTEXT_MODE": "low"}
    _seed(isolated_settings, raw)
    view = config.load_settings(migrate=True, strict=True)
    assert json.loads(view[tiers]) == {"main": "fast", "light": "fast"}
    assert not send_processing_options({}, model, False, "main")["processing_preference"]
    disk = json.loads(isolated_settings.read_bytes())
    assert disk[tiers] == raw[tiers] and disk["_role_acceleration"] == raw["_role_acceleration"]
    assert disk["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "full" and disk["OUROBOROS_CONTEXT_MODE"] == "max"


def test_old_writer_replaces_only_the_tiers_it_still_names():
    from ouroboros import config
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers
    from ouroboros.safety_config import SAFETY_RECHECK_PROCESSING_KEY as second

    saved = {tiers: {"main": "ultrafast", "safety": "fast", "fallback": ["fast", "fast"]}, second: "fast"}
    disk = json.loads(config.serialize_settings(saved))
    assert disk[tiers] == {"main": None, "safety": None, "fallback": [None, None]} and disk[second] is None
    assert config.role_tier_document(disk) == saved
    # A stale companion cannot restore a removed slot, a shortened chain or a blank picked in an old editor.
    disk[tiers] = {"main": "", "fallback": ["economy"]}
    disk[second] = "standard"
    assert config.role_tier_document(disk) == {tiers: disk[tiers], second: "standard"}
    assert "_role_acceleration" not in json.loads(config.serialize_settings(disk))
    assert json.loads(config.coerce_settings_raw({tiers: {"main": None}})[tiers]) == {"main": ""}


def test_owner_read_settings_raw_applies_the_same_normalization_as_load_settings(
        isolated_settings):
    """The seam: "raw" means "without the RATCHETS", never "without the migrations".
    Both readers answer the same owner values for the same document."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw

    _seed(isolated_settings, LEGACY_OWNER_DOCUMENT)
    raw = _owner_read_settings_raw()
    loaded = cfg.load_settings()

    for key, expected in MIGRATED_OWNER_VALUES.items():
        assert raw[key] == expected, key
        assert raw[key] == loaded[key], key
    assert "OUROBOROS_MODEL_CODE" not in raw
    assert "OUROBOROS_VISION_MODEL" not in raw
    assert "OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES" not in raw
    assert RETIRED_GHOST not in raw


def test_the_context_fit_route_is_the_provider_normalized_effective_route(
        isolated_settings, monkeypatch):
    """The read seam carries the vocabulary normalization only. The PROVIDER
    normalization is a separate derivation that is never persisted, so a consumer
    that needs the route the loop actually runs must re-derive it over the effective
    document. A direct-provider install with no explicit model has no main slot at
    all outside that derivation: read from the owner-raw document, the context-fit
    probe resolved a window for an OpenRouter model the loop never runs, and `fits`
    was computed against the wrong route on every ordinary task.

    The expectation comes from the LOOP side rather than from the resolver's own
    expression — an equality written as `_active_main_route(apply_runtime_provider_
    defaults(load_settings()))` restates the implementation and stays green if the
    implementation and the expectation drift together. `apply_task_start_settings()`
    is what a task start projects into the environment, so the model it leaves there
    IS the model the next task runs. That projection is rolled back before the route
    is resolved, so the resolver has to reach the same answer on its own instead of
    reading the environment the projection left behind."""
    import os

    from ouroboros.context_fit import _failed_route_evidence, resolve_context_fit_route
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.provider_models import provider_for_model
    from ouroboros.subagent_runtime import apply_task_start_settings

    monkeypatch.setattr(os, "environ", dict(os.environ))
    _seed(isolated_settings, {"ANTHROPIC_API_KEY": "sk-ant-test"})

    pristine = dict(os.environ)
    apply_task_start_settings()
    loop_model = os.environ["OUROBOROS_MODEL"]
    os.environ.clear()
    os.environ.update(pristine)

    assert provider_for_model(loop_model) == "anthropic", (
        "the fixture is a direct-provider install")
    # The fixture is not vacuous: the owner-raw document answers a different route.
    assert _active_main_route(_owner_read_settings_raw())["provider"] != "anthropic"

    route, _evidence = resolve_context_fit_route({"model": ""}, allow_fetch=False)
    assert route["model"] == loop_model, "the probe sized a model the loop never runs"
    assert route["provider"] == "anthropic"
    failed_route, _failed = _failed_route_evidence({"model": ""})
    assert failed_route == route


def test_a_pinned_snapshot_that_changed_refuses_every_reader(isolated_settings, monkeypatch):
    """One read primitive on both readers: under a strict benchmark pin the owner
    reader refuses a changed snapshot exactly as the loader does, instead of quietly
    serving the unverified file — and the context-fit route, which reads through the
    loader, does not resolve a route from an unverified document either."""
    from hashlib import sha256

    from ouroboros import config as cfg
    from ouroboros.context_fit import resolve_context_fit_route
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw

    _seed(isolated_settings, LEGACY_OWNER_DOCUMENT)
    monkeypatch.setenv(cfg.SETTINGS_INTEGRITY_ENV, "0" * 64)
    for reader in (cfg.load_settings, _owner_read_settings_raw):
        with pytest.raises(cfg.SettingsIntegrityError):
            reader()
    with pytest.raises(cfg.SettingsIntegrityError):
        resolve_context_fit_route({"model": ""}, allow_fetch=False)

    monkeypatch.setenv(cfg.SETTINGS_INTEGRITY_ENV, sha256(isolated_settings.read_bytes()).hexdigest())
    assert _owner_read_settings_raw()["TOTAL_BUDGET"] == 77.0
    assert cfg.load_settings()["TOTAL_BUDGET"] == 77.0
    route, _evidence = resolve_context_fit_route({"model": ""}, allow_fetch=False)
    assert route["model"]


def test_the_colab_re_run_reads_the_drive_document_through_the_same_normalization(tmp_path):
    """The third reader (spec 4.3.5-7, the Colab fixture): the quickstart re-reads the
    Drive ``settings.json`` it wrote last session and hands it to ``build_colab_settings``
    as ``existing``. That is an install's settings document like any other, so the same
    raw-stage normalization runs BEFORE the shipped defaults are merged (the launch knobs
    then win), and what ``write_colab_settings`` puts back on Drive is the one on-disk
    spelling. Folding only the slot rename kept the retired ghost, replaced the folded
    retention and review-cycle customizations with their defaults, and wrote all of it
    back to Drive as the owner's choices — the owner-endpoint defect, one reader over."""
    from ouroboros import config as cfg
    from ouroboros.colab_bootstrap import build_colab_settings, write_colab_settings

    out = build_colab_settings({}, existing=dict(LEGACY_OWNER_DOCUMENT))

    for key, expected in MIGRATED_OWNER_VALUES.items():
        assert out[key] == expected, key
    for legacy in RENAMED_LEGACY_KEYS:
        assert legacy not in out, f"{legacy} survived the re-run"
    assert RETIRED_GHOST not in out, "a retired key is written back to Drive"

    written = write_colab_settings(tmp_path / "drive", out)
    assert written.read_text(encoding="utf-8") == cfg.serialize_settings(out)
    assert json.loads(written.read_text(encoding="utf-8")) == out


def test_one_owner_endpoint_write_preserves_every_owner_customization(isolated_settings):
    """The defect, gone: turning auto-grant off changes auto-grant and nothing else,
    and the retired ghost leaves the file on the way through."""
    from ouroboros import config as cfg

    _seed(isolated_settings, LEGACY_OWNER_DOCUMENT)
    before = cfg.load_settings()

    app = _owner_app("api_owner_auto_grant", "/api/owner/auto-grant", isolated_settings.parent)
    response = TestClient(app).post("/api/owner/auto-grant", json={"enabled": False})
    assert response.status_code == 200, response.text

    after = cfg.load_settings()
    assert after["OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"] == "false", "the intended change"
    changed = {key for key in before if before[key] != after.get(key)}
    assert changed == {"OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"}, changed
    for key, expected in MIGRATED_OWNER_VALUES.items():
        assert after[key] == expected, key
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert RETIRED_GHOST not in stored, "the retired ghost survived a full rewrite"


def test_every_owner_endpoint_reaches_the_same_normalized_read(isolated_settings):
    """The fix is one seam, not five patches: each single-decision owner endpoint,
    and the generic save, take their document from ``_owner_read_settings_raw`` —
    directly, or through the locked read-modify-write primitive built on it. The set is
    closed over the two modules that own the owner write seam, which is where a second
    reader could appear; `gateway/onboarding.py` calls the same reader for its subagent
    preview, which is that reader used as intended rather than a bypass of it.

    The names are the SYNCHRONOUS bodies: every settings writer hands its body to a
    worker thread (the event loop must not freeze for a save), so the async endpoint
    is a two-line delegator and the document work lives in its ``_sync`` companion —
    the generic save one level deeper again, in the body its lock wrapper calls."""
    import ast

    from ouroboros.gateway import owner_settings as owner_mod
    from ouroboros.gateway import settings as settings_mod

    def _callers(module, callee: str) -> set:
        source = pathlib.Path(module.__file__).read_text(encoding="utf-8")
        return {
            node.name
            for node in ast.walk(ast.parse(source))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == callee
                for inner in ast.walk(node)
            )
        }

    # ``_owner_settings_document`` is that one reader's authored-document view (the save's provenance input).
    assert _callers(owner_mod, "_owner_read_settings_raw") == {"_owner_update_settings", "_owner_settings_document"}
    readers = _callers(settings_mod, "_owner_read_settings_raw") | _callers(
        settings_mod, "_owner_update_settings")
    assert readers == {
        "_api_owner_runtime_mode_sync",
        "_api_owner_auto_grant_sync",
        "_api_owner_context_mode_sync",
    }, readers
    # Generic Save reads the same effective/authored pair as GET, strictly before its conditional write.
    assert "_api_settings_post_locked" in _callers(settings_mod, "settings_read_view")
    from ouroboros.gateway import github_origin, safety_settings
    assert _callers(safety_settings, "_owner_update_settings") == {"_persist"}
    # The code copy's own writer takes the same strict read and the same conditional write.
    assert _callers(github_origin, "_owner_update_settings") == {"_save_choice"}
    assert _callers(github_origin, "settings_read_view") == {"_read_choice"}


def test_a_catalog_posted_through_the_generic_save_persists_the_roster(monkeypatch):
    """A roster posted through the generic Settings save must persist after the base composition:
    the PR-era computer carry reads this save's own strict, digest-bound view (``old_settings``),
    the same read the roster and pool judgements beside it already take — never a second loader read.
    ``allow_empty_review_pool`` is the documented request flag (popped before the merge, never a
    setting) so the pool judgement steps aside and the roster path itself is what is exercised."""
    import asyncio
    import json

    from starlette.requests import Request

    import ouroboros.gateway.settings as gws
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.configured_subagents import normalize_configured_subagents

    roster = json.dumps({"enabled": True, "items": [
        {"subagent_id": "scout", "recommended_use": "a first look", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "openai/gpt-5.5-mini"}}]})
    saved: dict = {}

    def _fake_write(payload, *, allow_elevation=False, allow_context_lowering=False,
                    authored_keys=(), boundary=None, expected_digest="", if_unchanged=None, unset=(), recovery=None):
        saved.clear()
        saved.update(payload)
        if boundary is not None:
            boundary.commit()
        return payload

    monkeypatch.setattr(gws, "settings_read_view", lambda **_: ({**SETTINGS_DEFAULTS, **saved}, dict(saved)))
    monkeypatch.setattr(gws, "_owner_write_settings", _fake_write)
    monkeypatch.setattr(gws, "_unrecognised_review_models", lambda models: [])
    monkeypatch.setattr(gws, "_apply_settings_to_env", lambda *a, **k: None)

    async def _receive():
        payload = {"OUROBOROS_SUBAGENTS": roster, "allow_empty_review_pool": True}
        return {"type": "http.request", "body": json.dumps(payload).encode()}

    request = Request({"type": "http", "method": "POST", "path": "/api/settings",
                       "headers": [("content-type", "application/json")],
                       "query_string": b"", "app": None}, receive=_receive)
    response = asyncio.run(gws.api_settings_post(request))
    assert response.status_code == 200, response.body
    assert json.loads(response.body)["status"] == "saved"
    assert saved["OUROBOROS_SUBAGENTS"] == normalize_configured_subagents(roster)[1]


def test_normalize_settings_raw_is_idempotent(isolated_settings):
    """Property: a reader may apply the normalization to an already-normalized
    document — which is what the owner endpoints' locked read-modify-write does on
    every save — and get the same document back. A migration that fired twice would
    otherwise re-promote a value it had already consumed."""
    from ouroboros import config as cfg

    documents = [
        LEGACY_OWNER_DOCUMENT,
        {},
        dict(cfg.SETTINGS_DEFAULTS),
        {"OUROBOROS_MODEL_HEAVY": "already/new", "OUROBOROS_MODEL_CODE": "old/loser"},
        # Both retired comma spellings: purged, never promoted into anything.
        {"OUROBOROS_SCOPE_REVIEW_MODEL": "pin", "OUROBOROS_SCOPE_REVIEW_MODELS": "a,b"},
        # An owner-authored cycle cap wins over the retired pass count that would seed it.
        {"OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES": "3", "OUROBOROS_REVIEW_MAX_CYCLES": "2"},
        {"OUROBOROS_SUBAGENT_WORKTREE_RETENTION_DAYS": 30,
         "OUROBOROS_SERVICE_LOG_RETENTION_DAYS": 14},
        {"OUROBOROS_MAX_WORKERS": "3", "MCP_SERVERS": '[{"name": "one"}]', "unknown_key": {"a": 1}},
        {RETIRED_GHOST: 9},
    ]
    for document in documents:
        once = cfg.normalize_settings_raw(document)
        assert cfg.normalize_settings_raw(once) == once, document
        assert cfg.normalize_settings_raw(dict(once)) == once, document
        # Pure: the caller's mapping is never mutated and nothing reaches the disk.
        snapshot = dict(document)
        cfg.normalize_settings_raw(document)
        assert document == snapshot
    assert not isolated_settings.exists()


@pytest.mark.parametrize(
    ("minimum", "maximum", "expected_minimum", "expected_maximum"),
    # The longest wait is the owner's optional number: the four hours every save wrote by itself read as none.
    [(30, 30, 60, 60), (30, 7200, 60, 7200), (900, 14400, 900, "")],
)
def test_wakeup_bounds_read_normalization_preserves_valid_values_and_does_not_write(
    isolated_settings, minimum, maximum, expected_minimum, expected_maximum,
):
    """Legacy short wake minima become the current effective floor in every
    read, while clean and owner-customized bounds remain byte-for-byte choices
    and a GET/read never rewrites settings.json."""
    from ouroboros import config as cfg

    _seed(isolated_settings, {
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
        "OUROBOROS_BG_WAKEUP_MIN": minimum,
        "OUROBOROS_BG_WAKEUP_MAX": maximum,
    })
    before = isolated_settings.read_bytes()
    loaded = cfg.load_settings()
    assert loaded["OUROBOROS_BG_WAKEUP_MIN"] == expected_minimum
    assert loaded["OUROBOROS_BG_WAKEUP_MAX"] == expected_maximum
    assert isolated_settings.read_bytes() == before


def test_a_stale_owner_read_cannot_overwrite_a_change_it_never_saw(isolated_settings):
    """The unlocked read-modify-write, closed: a decision taken from an earlier read
    is bound to the document that read saw."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import (
        SettingsPreconditionFailed,
        _owner_update_settings,
        settings_document_digest,
    )

    _seed(isolated_settings, {"TOTAL_BUDGET": 10.0})
    stale = settings_document_digest()
    _seed(isolated_settings, {"TOTAL_BUDGET": 10.0, "OUROBOROS_MAX_ROUNDS": 42})

    with pytest.raises(SettingsPreconditionFailed):
        _owner_update_settings(lambda current: {**current, "TOTAL_BUDGET": 99.0}, stale)
    assert cfg.load_settings()["OUROBOROS_MAX_ROUNDS"] == 42, "the other change was reverted"
    assert cfg.load_settings()["TOTAL_BUDGET"] == 10.0

    _owner_update_settings(lambda current: {**current, "TOTAL_BUDGET": 99.0},
                           settings_document_digest())
    assert cfg.load_settings()["TOTAL_BUDGET"] == 99.0
    assert cfg.load_settings()["OUROBOROS_MAX_ROUNDS"] == 42


def test_a_transform_that_returns_nothing_writes_nothing(isolated_settings):
    """A no-change decision must not rewrite the file — the rewrite would race a
    concurrent save for zero information gain."""
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _seed(isolated_settings, {"TOTAL_BUDGET": 10.0})
    before = isolated_settings.read_bytes()
    before_mtime = isolated_settings.stat().st_mtime_ns

    _owner_update_settings(lambda _current: None)

    assert isolated_settings.read_bytes() == before
    assert isolated_settings.stat().st_mtime_ns == before_mtime


def test_an_unreadable_settings_file_never_compares_equal(monkeypatch):
    """Exactly two digests can ever COMPARE EQUAL: a real digest and the absent
    sentinel. Folding every read failure of one exception class into one stable
    token would let a swap between two DIFFERENT unreadable files satisfy the
    staleness check — fail-OPEN, and reachable, because a reader silently falls
    back to defaults when it cannot read while the atomic rename still lands.

    The refusal is injected rather than provoked with chmod 0o000: on Windows chmod
    only toggles the read-only bit, so the unreadable branch would never run."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import settings_document_digest

    class _Unreadable:
        def read_bytes(self):
            raise PermissionError("injected: settings unreadable")

    monkeypatch.setattr(cfg, "SETTINGS_PATH", _Unreadable(), raising=False)
    first = settings_document_digest()
    second = settings_document_digest()

    assert first.startswith("unreadable:") and second.startswith("unreadable:")
    assert first != second, "an unreadable file must refuse, never satisfy equality"


def test_every_settings_writer_puts_the_one_serializers_bytes_on_disk(isolated_settings):
    """One serializer, one spelling. Drive every writer, including both locked boot
    upgrades and the Colab generator for the Drive root. The three prologue-routed
    savers produce identical bytes for identical content. Every path leaves exactly
    ``serialize_settings(document).encode("utf-8")`` on disk.
    The writers once disagreed on ``ensure_ascii``, and a writer
    that re-derived the JSON text itself agreed with the serializer only by coincidence:
    mutate the serializer and that writer keeps its old spelling while the others follow.
    So besides the bytes, each writer is required to CALL the serializer.

    The comparison is on BYTES against the serializer's own output, so a trailing newline
    or a platform newline translation that crept in after the serializer fails it. The
    half no Linux run can observe is pinned on the MECHANISM: ``Path.write_text`` and a
    text-mode ``open`` translate ``\n`` to ``\r\n`` on Windows and the byte-exact helpers
    never do, so every commit a writer makes must be one of those helpers (or
    ``Path.write_bytes``, the config saver's rename-less fallback) and nothing else that
    reaches the disk — a positive rule, because denying one spelling of a text-mode
    write let a text-mode ``open`` through.

    The spelling itself is pinned as a golden too. Once every writer calls the serializer
    the agreement above cannot see the serializer change at all — a serializer that
    started appending a newline or escaping non-ASCII would be green on every writer at
    once — and the spelling is what the digest precondition, a pinned benchmark snapshot
    and the migration's convergence observe. The golden is the one half of this pin that
    still reads the serializer."""
    import ast
    import re

    from ouroboros import config as cfg
    from ouroboros.colab_bootstrap import write_colab_settings
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.packaged_cli import _save_settings

    document = {"TOTAL_BUDGET": 10.0, "OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE": "приоритет"}
    on_disk: dict[str, bytes] = {}

    cfg.save_settings(dict(document))
    on_disk["config.save_settings"] = isolated_settings.read_bytes()
    isolated_settings.unlink()

    _owner_update_settings(lambda _current: dict(document))
    on_disk["owner_settings._owner_update_settings"] = isolated_settings.read_bytes()
    isolated_settings.unlink()

    _save_settings(isolated_settings, dict(document))
    on_disk["packaged_cli._save_settings"] = isolated_settings.read_bytes()

    # Exercise each upgrade in isolation so one cannot repair a wrong spelling from the other.
    _seed(isolated_settings, {**document, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"light": "fast"}})
    cfg.load_settings(migrate=True)
    on_disk["safety_config._migrate_consciousness_safety"] = isolated_settings.read_bytes()
    assert "_role_acceleration" not in json.loads(isolated_settings.read_bytes())
    _seed(isolated_settings, {**document, "OUROBOROS_CONTEXT_MODE": "low", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"})
    cfg.load_settings(migrate=True)
    on_disk["context_mode_compat.normalize_and_persist_context_mode_compat"] = (
        isolated_settings.read_bytes())

    on_disk["colab_bootstrap.write_colab_settings"] = write_colab_settings(
        isolated_settings.parent / "drive", dict(document)).read_bytes()

    routed = [on_disk[name] for name in ("config.save_settings",
                                         "owner_settings._owner_update_settings",
                                         "packaged_cli._save_settings")]
    assert routed[0] == routed[1] == routed[2]
    for name, written in on_disk.items():
        raw_migration = name.startswith(("safety_config.", "context_mode_compat."))
        assert written == cfg.serialize_settings(json.loads(written), preserve_tier_encoding=raw_migration).encode("utf-8"), (
            f"{name}: the file is not exactly the serializer's bytes for the document it "
            "holds: something between serialize_settings and the disk re-derived the text, "
            "added a trailing newline or translated a newline")
        assert "приоритет".encode("utf-8") in written, f"{name} escaped a non-ASCII value"

    byte_exact = {"write_text_atomic(", "write_bytes_atomic(", "atomic_write_json(", ".write_bytes("}
    repo = pathlib.Path(__file__).resolve().parents[1]
    for relpath, name in SETTINGS_WRITERS:
        source = (repo / relpath).read_text(encoding="utf-8")
        (node,) = [n for n in ast.walk(ast.parse(source))
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
        assert calls_function(node, "serialize_settings"), (
            f"{relpath}::{name} persists a settings document without calling the one "
            "serializer: its bytes agree with the others only while nobody changes either.")
        assert calls_function(node, "settings_publication_boundary"), (
            f"{relpath}::{name} persists a settings document without entering the physical "
            "publication boundary: a write during an unfinished owner Reset would land on disk "
            "instead of refusing with the typed no-save.")
        commits = re.findall(
            r"write_text_atomic\(|write_bytes_atomic\(|atomic_write_json\(|\.write_bytes\("
            r"|\.write_text\(|\.write\(|json\.dump\(|\bopen\(",
            ast.get_source_segment(source, node) or "")
        assert commits and set(commits) <= byte_exact, (
            f"{relpath}::{name} commits a settings document through {sorted(set(commits))}: a "
            "text-mode write turns every newline into CRLF on Windows while the other writers "
            "keep LF. Commit through utils.write_text_atomic (or write_bytes), which is "
            "byte-exact everywhere.")

    assert cfg.serialize_settings(document) == (
        '{\n  "TOTAL_BUDGET": 10.0,\n  "OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE": "приоритет"\n}'
    ), "the one on-disk spelling changed: UTF-8 (ensure_ascii=False), two-space indent, no trailing newline"


def test_only_settings_and_start_can_ask_to_save_a_provider_an_unfinished_update_needs():
    """A ``RecoveryRequest`` is what lets a write ask that question and take its answer. A tool, a skill, boot or
    another owner control that made one would answer for the owner."""
    import ast

    repo = pathlib.Path(__file__).resolve().parents[1]
    doors = set()
    for path in (repo / "server.py", repo / "launcher.py", *(repo / "ouroboros").rglob("*.py"),
                 *(repo / "supervisor").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "RecoveryRequest" in source:
            doors.update((path.relative_to(repo).as_posix(), node.name) for node in ast.walk(ast.parse(source))
                         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and calls_function(node, "RecoveryRequest"))
    assert doors == {("ouroboros/gateway/settings.py", "_api_settings_post_locked"),
                     ("ouroboros/gateway/onboarding.py", "api_onboarding_complete")}


# What makes ``launch_roots.read_witness`` answer ``unreadable``: a directory where the
# witness FILE belongs, so ``read_bytes`` raises. A fixture that left the witness absent
# instead would be read as confirmed first use and prove nothing about the unreadable branch.
_UNREADABLE_WITNESS = object()


def _write_profile_witness(root: pathlib.Path, document) -> None:
    """Seed a target profile's initialization witness, or its unreadable stand-in.

    ``None`` is confirmed first use (the witness must not exist), ``bytes`` and a ``dict``
    are the witness file's content, ``_UNREADABLE_WITNESS`` is a profile whose witness cannot
    be read. Any other value is a broken fixture and is refused, so a stray argument can
    never be read as a state the caller did not name."""
    if document is None:
        return  # first use: witness file must not exist
    state = root / "state"
    state.mkdir(parents=True, exist_ok=True)
    target = state / "state.initialized.json"
    if document is _UNREADABLE_WITNESS:
        target.mkdir()
    elif isinstance(document, bytes):
        target.write_bytes(document)
    elif isinstance(document, dict):
        target.write_text(json.dumps(document), encoding="utf-8")
    else:
        raise TypeError(f"witness fixture: unsupported {type(document).__name__}")


def test_publication_boundary_publishes_first_use_and_ordinary_profile(tmp_path):
    """A confirmed-missing (first use) and an ordinary ``ok`` profile both proceed: the
    boundary yields so the caller commits its bytes. This is the positive protective case —
    the gate must not refuse a profile that is not mid-Reset."""
    from ouroboros.settings_integrity import settings_publication_boundary

    cases = (("first-use", None),
             ("ordinary", {"initialization_id": "x", "phase": "complete", "work_root_basis": "home"}))
    for label, witness in cases:
        root = tmp_path / label
        root.mkdir()
        _write_profile_witness(root, witness)
        landed = False
        with settings_publication_boundary(root):
            landed = True
        assert landed, f"{label} must publish (no Reset is in progress)"


def test_publication_boundary_refuses_only_a_proven_unfinished_reset(tmp_path):
    """Only a proven unfinished owner Reset maps to ``reset_interrupted`` (the same typed
    no-save the boot witness already returns), and the commit never runs — no bytes, no
    post-save action. Both the explicit ``resetting`` and the legacy ``pending`` Reset are
    proven unfinished Resets in ``launch_roots.read_witness`` (lines 128-153)."""
    from ouroboros.settings_integrity import SettingsPublicationRefused, settings_publication_boundary

    explicit = {"initialization_id": "x", "phase": "resetting", "origin": "owner_reset",
                "work_root_basis": "home"}
    legacy = {"initialization_id": "x", "phase": "pending", "origin": "owner_reset"}  # no reset_receipt
    for label, witness in (("explicit", explicit), ("legacy", legacy)):
        root = tmp_path / label
        root.mkdir()
        _write_profile_witness(root, witness)
        landed = False
        with pytest.raises(SettingsPublicationRefused) as exc:
            with settings_publication_boundary(root):
                landed = True
        assert exc.value.cause == "reset_interrupted", label
        assert not landed, "a refused publication must not run the caller's commit"


def test_publication_boundary_reports_an_unproved_witness_its_own_cause(tmp_path):
    """An unproved witness (invalid or unreadable) refuses with its OWN cause and never
    pretends a Reset was observed; the commit still does not run."""
    from ouroboros.settings_integrity import SettingsPublicationRefused, settings_publication_boundary

    cases = (("no-id", {"phase": "complete"}),
             ("bad-utf8", b"\xffnot json"),
             ("unreadable", _UNREADABLE_WITNESS))  # a directory where the witness belongs
    for label, witness in cases:
        root = tmp_path / label
        root.mkdir()
        _write_profile_witness(root, witness)
        landed = False
        with pytest.raises(SettingsPublicationRefused) as exc:
            with settings_publication_boundary(root):
                landed = True
        assert exc.value.cause.startswith("witness_"), (label, exc.value.cause)
        assert exc.value.cause != "reset_interrupted", f"{label} must not pretend a Reset"
        assert not landed


def test_an_unacquirable_state_lock_is_its_own_typed_no_save_never_the_callers_error(tmp_path):
    """Two different failures, kept apart. An ``OSError`` raised while ACQUIRING the profile
    state lock — here the real acquisition meeting a ``locks`` name that is not a directory,
    the same class as a permission refusal — is the boundary's own typed
    ``state_lock_unavailable`` no-save: nothing was read, the caller's commit never runs, and
    its text carries no path or errno. An ``OSError`` raised by the CALLER's own commit inside
    the section keeps its type and message — a failed write is never reported as a refused
    save, and a refused save never hides a failed write."""
    from ouroboros.gateway.owner_settings import settings_write_refusal
    from ouroboros.settings_integrity import SettingsPublicationRefused, settings_publication_boundary

    broken = tmp_path / "no-lock-dir"
    broken.mkdir()
    (broken / "locks").write_text("a file where the lock directory belongs", encoding="utf-8")
    landed = False
    with pytest.raises(SettingsPublicationRefused) as refused:
        with settings_publication_boundary(broken):
            landed = True
    assert refused.value.cause == "state_lock_unavailable"
    assert str(broken) not in str(refused.value) and "locks" not in str(refused.value)
    assert not landed, "an unacquirable lock must not run the caller's commit"
    # The owner writer answers it as its own typed refusal: one code, the cause as reason_code.
    answer = settings_write_refusal(refused.value)
    assert answer is not None and answer.status_code == 503
    body = json.loads(answer.body)
    assert body["saved"] is False and body["code"] == "settings_publication_refused"
    assert body["reason_code"] == "state_lock_unavailable"

    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    with pytest.raises(OSError) as writer_error:
        with settings_publication_boundary(ordinary):
            raise OSError("the settings document could not be replaced")
    assert str(writer_error.value) == "the settings document could not be replaced"


def test_the_real_settings_writer_publishes_an_ordinary_profile_and_refuses_a_proven_reset(
        isolated_settings):
    """The boundary seen through the writer that actually persists the owner's document, not
    through a local list: ``config.save_settings`` on an ordinary profile leaves exactly the
    serializer's bytes for what it persists, and on a profile whose witness proves an
    unfinished owner Reset the SAME writer answers the typed no-save before its commit, the
    file keeping the bytes the previous save left. Both profiles are synthetic corrected
    witnesses; the two halves differ in one fact — the phase the Reset wrote."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import settings_write_refusal
    from ouroboros.settings_integrity import SettingsPublicationRefused

    profile = isolated_settings.parent  # the fixture's DATA_DIR: the boundary root this writer uses
    _write_profile_witness(profile, {"initialization_id": "abc", "phase": "complete",
                                     "work_root_basis": "home"})
    document = {"TOTAL_BUDGET": 10.0}
    expected = cfg.serialize_settings(cfg.prepare_settings_for_persist(dict(document))).encode("utf-8")

    cfg.save_settings(dict(document))
    landed = isolated_settings.read_bytes()
    assert landed == expected, "the ordinary save did not land the serializer's bytes"
    assert json.loads(landed)["TOTAL_BUDGET"] == 10.0

    _write_profile_witness(profile, {"initialization_id": "abc", "phase": "resetting",
                                     "origin": "owner_reset", "work_root_basis": "home"})
    with pytest.raises(SettingsPublicationRefused) as refused:
        cfg.save_settings({"TOTAL_BUDGET": 12.0})
    assert refused.value.cause == "reset_interrupted"
    answer = settings_write_refusal(refused.value)
    assert answer is not None and answer.status_code == 409
    assert json.loads(answer.body)["code"] == "reset_interrupted"
    assert isolated_settings.read_bytes() == landed, "a refused save wrote its bytes"


def test_the_packaged_bootstrap_writes_the_path_the_prologue_reads(isolated_settings, tmp_path,
                                                                    monkeypatch):
    """The packaged saver owns its own path, and the persistence prologue proves its
    ratchets against ``config.SETTINGS_PATH``. That is only honest while the two are
    the same file, which holds by construction in a process that carries no path
    override: both derive from ``Path.home() / "Ouroboros"``. Asserted as the property
    (the two resolutions, computed), not as the text of either resolver. The packaged
    runtime ignores the environment by design (the inner CLI child is handed the
    packaged paths explicitly), so the identity is CONDITIONAL on the outer process
    having no override — disclosed in the saver's docstring, dormant while the
    bootstrap callback has no caller."""
    from ouroboros import config as cfg
    from ouroboros import packaged_cli

    for key in ("OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR", "OUROBOROS_DATA_DIR",
                "OUROBOROS_SETTINGS_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(packaged_cli, "_find_bundle_root", lambda _paths: tmp_path)
    monkeypatch.setattr(packaged_cli, "_find_embedded_python", lambda _root: tmp_path / "python")
    monkeypatch.setattr(packaged_cli, "_read_version", lambda _root: "0.0.0")

    runtime = packaged_cli.resolve_packaged_runtime()
    assert runtime.data_dir / "settings.json" == cfg.resolve_data_dir() / "settings.json"

    # ...and the bootstrap wires its saver to exactly that file: the context it hands
    # `bootstrap_repo` names the file, and its saver persists there in seam bytes.
    contexts: list = []
    monkeypatch.setattr(packaged_cli, "select_git", lambda *a, **kw: "system")
    monkeypatch.setattr(packaged_cli, "bootstrap_repo", contexts.append)
    scratch = packaged_cli.PackagedRuntime(
        bundle_root=tmp_path, embedded_python=tmp_path / "python", app_root=tmp_path,
        repo_dir=tmp_path / "repo", data_dir=tmp_path / "data", app_version="0.0.0")
    packaged_cli._bootstrap_runtime(scratch)
    (context,) = contexts
    assert context.settings_path == scratch.data_dir / "settings.json"
    # A first save creates the file, so it carries a new install's two Safety levels, as every creating write does.
    created = cfg.serialize_settings(cfg.prepare_settings_for_persist({"TOTAL_BUDGET": 1.0})).encode("utf-8")
    context.save_settings({"TOTAL_BUDGET": 1.0})
    assert context.settings_path.read_bytes() == created
    first = json.loads(created)
    assert (first["OUROBOROS_SAFETY_MODE"], first["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"]) == ("light", "full")
    # A second sparse save keeps the pair: a level the file holds stays when a write leaves it out.
    context.save_settings({"TOTAL_BUDGET": 1.5})
    second = json.loads(context.settings_path.read_text(encoding="utf-8"))
    assert (second.get("OUROBOROS_SAFETY_MODE"), second.get("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE")) == ("light", "full")

    # ...and it takes the write GUARDS on that same path. A bootstrap save is still a
    # settings write: under a strict benchmark pin it must refuse like the other two
    # writers instead of overwriting the snapshot the pin exists to hold still.
    before = context.settings_path.read_bytes()
    monkeypatch.setenv(cfg.SETTINGS_INTEGRITY_ENV, "0" * 64)
    with pytest.raises(cfg.SettingsIntegrityError):
        context.save_settings({"TOTAL_BUDGET": 2.0})
    assert context.settings_path.read_bytes() == before


def test_a_write_that_leaves_a_saved_safety_level_out_keeps_it_and_only_an_unset_removes_it(isolated_settings):
    """Absent from an existing document, the owner's level reads ``full`` and the own-life level is seeded from it, so
    a whole-document write that leaves a saved level out would move the level in force. The persistence prologue
    carries a saved level such a write omits (``config.prepare_settings_for_persist``); the one way a writer removes
    it is its explicit ``unset``, which the owner writer applies after that prologue (``_owner_update_settings``)."""
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import _owner_write_settings

    _seed(isolated_settings, {"TOTAL_BUDGET": 10.0, "OUROBOROS_SAFETY_MODE": "light",
                              "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"})
    _owner_write_settings({"TOTAL_BUDGET": 11.0})
    kept = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert (kept.get("OUROBOROS_SAFETY_MODE"), kept.get("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE")) == ("light", "full")
    assert kept["TOTAL_BUDGET"] == 11.0 and cfg.get_safety_mode() == "light"

    _owner_write_settings({"TOTAL_BUDGET": 12.0}, unset=("OUROBOROS_SAFETY_MODE",))
    removed = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert "OUROBOROS_SAFETY_MODE" not in removed and removed.get("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE") == "full"
    assert removed["TOTAL_BUDGET"] == 12.0 and cfg.get_safety_mode() == "full"  # an existing document's default


# ---------------------------------------------------------------------------
# The retired-key seam. It had no test at all: nothing proved a retired key ever
# leaves the owner's file, and nothing proved a live key cannot be retired by
# accident. Both halves matter — `settings.json` is the owner's document, so an
# unrecognized key is deliberately KEPT, and only membership in this list makes a
# key's absence intentional rather than data loss.
# ---------------------------------------------------------------------------


def test_a_retired_key_is_absent_from_the_defaults_that_offer_it():
    """Retirement is a two-part statement. A key still in ``SETTINGS_DEFAULTS``
    would be dropped by the read and re-supplied by the defaults merge on the very
    same call — a loop that reads as "retired" and behaves as "live"."""
    from ouroboros import config as cfg

    assert cfg.RETIRED_SETTING_KEYS, "the seam exists"
    overlap = set(cfg.RETIRED_SETTING_KEYS) & set(cfg.SETTINGS_DEFAULTS)
    assert not overlap, overlap
    assert not set(cfg.RETIRED_SETTING_KEYS) & set(cfg.settings_env_keys())


def test_a_retired_key_is_absent_from_every_surface_that_would_react_to_it():
    """The half that neither reading nor writing covers: the surfaces that CLASSIFY a
    key. The settings endpoint answers "applied immediately" or "restart required" per
    saved key, and the ARCHITECTURE settings table gives each key a default — both would
    then be talking about a knob no reader will ever serve again. Pinned over the whole
    retired list rather than over the names one retirement happened to add, so the next
    retirement is covered by membership instead of by remembering.

    A documentation ROW is not the defect and is not forbidden: telling an owner where
    the value they wrote under the old key went is the point of a retirement, and three
    retired keys carry exactly such a row today. What may not survive is the DEFAULT
    column offering a value, because that is the table saying the key is still a knob."""
    from ouroboros import config as cfg
    from ouroboros import settings_scales
    from ouroboros.gateway import settings as settings_mod

    documented = architecture_text().splitlines()
    for key in cfg.RETIRED_SETTING_KEYS:
        assert key not in settings_scales.IMMEDIATE_SETTINGS, key
        assert key not in settings_mod._RESTART_REQUIRED_KEYS, key
        for row in [line for line in documented if line.startswith(f"| {key} |")]:
            default = row.split("|")[2].strip()
            assert default.startswith("(") and default.endswith(")"), (
                f"{key} is retired, but its settings-table row still offers the default "
                f"{default!r} — a default no reader will ever serve. State its status "
                f"instead, the way `(retired)` and `(env-only)` do.")


# The review-lane keys are RETIRED but their value is MIGRATED, not dropped
# (`review_pool_migration`, PR-3): a readable lanes document is consumed into reviewer
# rows of OUROBOROS_SUBAGENTS at the same read seam, so every reader still serves
# none of the five keys. An UNREADABLE lanes value is the one retired key that stays
# in the document — for the owner, not as a ghost (tests/test_retired_settings_chat_notice.py).
_READABLE_LANES_PROBE = json.dumps({
    "triad": [{"slot_id": "t", "route": {"kind": "api_chat", "target_id": "probe/one"}, "delivery": "packet"}],
    "scope": [{"slot_id": "s", "route": {"kind": "api_chat", "target_id": "probe/one"}}],
})


def _retired_probe_document() -> dict:
    from ouroboros import config as cfg

    stored = {key: "9999" for key in cfg.RETIRED_SETTING_KEYS}
    stored["OUROBOROS_REVIEWER_SLOTS"] = _READABLE_LANES_PROBE
    return stored


def test_a_retired_key_is_dropped_by_every_reader(isolated_settings):
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw

    stored = _retired_probe_document()
    stored["TOTAL_BUDGET"] = 12.0
    _seed(isolated_settings, stored)

    for reader in (cfg.load_settings, _owner_read_settings_raw):
        settings = reader()
        assert settings["TOTAL_BUDGET"] == 12.0
        for key in cfg.RETIRED_SETTING_KEYS:
            assert key not in settings, f"{reader.__name__} still serves {key}"


def test_a_retired_key_leaves_the_file_on_the_next_owner_write(isolated_settings):
    """A read that drops the ghost is only half the retirement: the file the owner
    keeps must stop carrying it too. It does, without a migration step, because
    every writer persists what a reader produced — including the owner-endpoint
    path, which is the one that previously wrote the ghost straight back."""
    from ouroboros import config as cfg

    stored = _retired_probe_document()
    stored["TOTAL_BUDGET"] = 12.0
    _seed(isolated_settings, stored)

    app = _owner_app("api_owner_auto_grant", "/api/owner/auto-grant", isolated_settings.parent)
    response = TestClient(app).post("/api/owner/auto-grant", json={"enabled": True})
    assert response.status_code == 200, response.text

    on_disk = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert on_disk["TOTAL_BUDGET"] == 12.0
    for key in cfg.RETIRED_SETTING_KEYS:
        assert key not in on_disk, f"{key} survived an owner-endpoint write"


def test_a_live_setting_cannot_be_retired_by_accident():
    """The inverse tripwire: three keys that look retired and are not. A behavioural
    no-op is not the test — the activity-model pair replaced the retired flat
    wall-clock timeouts and governs real deadlines, and the singular fallback env
    alias is a live benchmark contract read by ``parse_fallback_chain``."""
    from ouroboros import config as cfg

    assert "OUROBOROS_MODEL_FALLBACK" not in cfg.RETIRED_SETTING_KEYS
    assert cfg.parse_fallback_chain is not None
    for key in ("OUROBOROS_TASK_IDLE_TIMEOUT_SEC", "OUROBOROS_TASK_ABS_CEILING_SEC"):
        assert key in cfg.SETTINGS_DEFAULTS
        assert key not in cfg.RETIRED_SETTING_KEYS


def test_a_retired_comma_list_triad_is_not_dropped_silently(isolated_settings, caplog):
    """Review M2, the first 7.0 boot. An install that configured its review
    panel with the comma-list keys loses that configuration on upgrade: the
    keys are in RETIRED_SETTING_KEYS, so the raw-stage normalization purges
    them before migration, and the install runs the SHIPPED default reviewer
    panel instead. That is the ratified migration ("move the config to the
    successor surface BEFORE the upgrade" — today the review pool, the reviewer
    rows of OUROBOROS_SUBAGENTS), but it happened without a word: nothing in
    the runtime told the owner which keys went, or what replaced them.

    The notice is ONE line per process per dropped set — the seam is on every
    settings read, so a per-call emission would be a log flood.
    """
    import logging

    from ouroboros import config as cfg

    cfg._RETIREMENT_NOTICE_SEEN.clear()
    document = {
        "OUROBOROS_REVIEW_MODELS": "a/one,b/two",
        "OUROBOROS_SCOPE_REVIEW_MODEL": "c/three",
        "OUROBOROS_ADVISORY_REVIEW_ROUTE": "native",
        "TOTAL_BUDGET": 10.0,
    }

    with caplog.at_level(logging.WARNING, logger="ouroboros.config"):
        loaded = cfg.normalize_settings_raw(document)
        repeat = cfg.normalize_settings_raw(dict(document))

    # Behavior is unchanged: the keys are still dropped, nothing else is.
    assert "OUROBOROS_REVIEW_MODELS" not in loaded
    assert "OUROBOROS_SCOPE_REVIEW_MODEL" not in loaded
    assert "OUROBOROS_ADVISORY_REVIEW_ROUTE" not in loaded
    assert loaded["TOTAL_BUDGET"] == 10.0
    assert repeat == loaded

    notices = [r.getMessage() for r in caplog.records if "retired" in r.getMessage()]
    assert len(notices) == 1, notices
    for key in document:
        if key != "TOTAL_BUDGET":
            assert key in notices[0], key
    assert "OUROBOROS_SUBAGENTS" in notices[0] and "review pool" in notices[0]
    assert "OUROBOROS_REVIEWER_SLOTS" not in notices[0], "the lanes are retired too; never named as the successor"
    assert "shipped" in notices[0].lower()


def test_the_retirement_notice_names_the_successor_the_table_states(
    isolated_settings, caplog,
):
    """The FIRST of the notice's two non-comma shapes. Any dropped set without
    comma-list keys used to get one fixed sentence: "no replacement setting:
    what they used to configure is fixed behavior in this release". That is
    false for a retired key this retirement table gives a successor — the flat
    wall-clock pair was superseded by the activity model, and the acceptance
    pass count is migrated into the shared review-cycle cap — so an owner told
    there is no replacement stops looking for the setting that took over.
    RETIRED_SETTING_SUCCESSORS is the decision table the notice reads, and a key
    absent from it gets the neutral clause instead (sibling test), never an
    invented successor.
    """
    import logging

    from ouroboros import config as cfg
    from ouroboros.settings_defaults import (
        RETIRED_SETTING_KEYS,
        RETIRED_SETTING_SUCCESSORS,
        REVIEW_POOL_MIGRATED_SETTING_KEYS,
    )

    # The map classifies INSIDE the retirement tuple: a successor for a key that
    # is not retired would name a migration nothing performs.
    assert set(RETIRED_SETTING_SUCCESSORS) <= set(RETIRED_SETTING_KEYS)
    # And a MIGRATED key is not a reportable loss: the acceptance pass count is
    # consumed into the shared cap before the purge computes the dropped set, so
    # an entry for it would promise a notice line nothing can emit.
    assert "OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES" not in RETIRED_SETTING_SUCCESSORS
    # The review-lane keys are the one migrated class the table DOES name (the
    # catalog is their successor for the RC auditor and for a migration that could
    # not finish, which keeps them in the document); a readable document is
    # consumed before the purge, so this notice never carries them either — the
    # migration's own owner message does (tests/test_review_pool_migration.py).
    for key in REVIEW_POOL_MIGRATED_SETTING_KEYS:
        assert RETIRED_SETTING_SUCCESSORS[key] == ("OUROBOROS_SUBAGENTS",), key

    # The document is DERIVED from the table, not spelled out: the D04 grep gate
    # (tests/test_legacy_timeout_retirement.py) lets the retired wall-clock pair
    # appear only in the retirement SSOT and its own audits, and this pin is
    # about the CLASS "a retired key whose successor the table states", not about
    # one key's spelling.
    successor_bearing = sorted(set(RETIRED_SETTING_SUCCESSORS) - set(REVIEW_POOL_MIGRATED_SETTING_KEYS))
    assert successor_bearing, "the notice's successor shape needs a member"
    document = dict.fromkeys(successor_bearing, 900)
    document["OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES"] = 3
    document["TOTAL_BUDGET"] = 10.0

    cfg._RETIREMENT_NOTICE_SEEN.clear()
    with caplog.at_level(logging.WARNING, logger="ouroboros.config"):
        loaded = cfg.normalize_settings_raw(document)

    for key in successor_bearing:
        assert key not in loaded, key
    assert loaded["TOTAL_BUDGET"] == 10.0
    # Migrated, hence unreported: cycles = passes + 1, and the notice is silent.
    assert loaded["OUROBOROS_REVIEW_MAX_CYCLES"] == "4"
    notices = [r.getMessage() for r in caplog.records if "retired" in r.getMessage()]
    assert len(notices) == 1, notices
    assert "OUROBOROS_ACCEPTANCE_MAX_IMPROVEMENT_PASSES" not in notices[0]
    for key in successor_bearing:
        for successor in RETIRED_SETTING_SUCCESSORS[key]:
            assert successor in notices[0], successor
    assert "fixed behavior" not in notices[0]


def test_the_retirement_notice_invents_no_successor_when_the_table_states_none(
    isolated_settings, caplog,
):
    """The SECOND shape, and the reason the two are separate clauses rather than
    one sentence about the whole dropped set. The observability retention knob
    really has no successor setting (manifests and blobs are preserved
    indefinitely by contract) and the plan-task swarm timeouts have none this
    table states per key, so the notice says they are gone and points at the
    release notes — without promising a replacement key, and without the older
    claim that their effect is now fixed behavior, which for the swarm timeouts
    was never established.
    """
    import logging

    from ouroboros import config as cfg
    from ouroboros.settings_defaults import RETIRED_SETTING_SUCCESSORS

    cfg._RETIREMENT_NOTICE_SEEN.clear()
    with caplog.at_level(logging.WARNING, logger="ouroboros.config"):
        cfg.normalize_settings_raw({
            "OUROBOROS_OBSERVABILITY_RETENTION_DAYS": 30,
            "OUROBOROS_PLAN_TASK_SWARM_TIMEOUT_SEC": 60,
        })

    notices = [r.getMessage() for r in caplog.records if "retired" in r.getMessage()]
    assert len(notices) == 1, notices
    assert "OUROBOROS_OBSERVABILITY_RETENTION_DAYS" in notices[0]
    assert "OUROBOROS_PLAN_TASK_SWARM_TIMEOUT_SEC" in notices[0]
    assert "removed, not honored" in notices[0]
    assert "release notes" in notices[0]
    assert "fixed behavior" not in notices[0]
    for successors in RETIRED_SETTING_SUCCESSORS.values():
        for successor in successors:
            assert successor not in notices[0], successor


def test_the_retirement_notice_stays_quiet_for_a_document_without_ghosts(
    isolated_settings, caplog,
):
    import logging

    from ouroboros import config as cfg

    cfg._RETIREMENT_NOTICE_SEEN.clear()
    with caplog.at_level(logging.WARNING, logger="ouroboros.config"):
        cfg.normalize_settings_raw({"TOTAL_BUDGET": 10.0})

    assert [r.getMessage() for r in caplog.records] == []


def test_a_settings_read_takes_no_lock_and_reads_a_torn_document_again_behind_its_writer(isolated_settings,
                                                                                         monkeypatch):
    """An ordinary read never creates, waits on or removes ``settings.json.lock`` (every reader of every
    process once serialized on that one name). A document caught mid-way by ``save_settings``' in-place
    fallback (truncate, then write: a prefix of one JSON object never decodes) is read once more behind
    the lock its writer holds until the bytes are complete, never answered with defaults; a document
    that stays undecodable is read again once, not in a loop."""
    from ouroboros import config as cfg

    _seed(isolated_settings, {**LEGACY_OWNER_DOCUMENT, "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
                              "TOTAL_BUDGET": 33.0})
    foreign = pathlib.Path(str(isolated_settings) + ".lock")
    foreign.write_text("pid=1 ts=0\n")  # another process's writer holds the lock
    held = foreign.stat().st_mtime_ns
    taken = []
    monkeypatch.setattr(cfg, "_acquire_settings_lock", lambda timeout=2.0: taken.append("read") or None)
    assert cfg.load_settings()["TOTAL_BUDGET"] == 33.0
    assert taken == [] and foreign.stat().st_mtime_ns == held

    complete = isolated_settings.read_bytes()
    isolated_settings.write_bytes(complete[: len(complete) // 2])  # the in-place fallback, caught mid-write

    def writer_finishes(timeout=2.0):
        taken.append("torn")
        isolated_settings.write_bytes(complete)  # the writer completes before it releases its lock
        return None

    monkeypatch.setattr(cfg, "_acquire_settings_lock", writer_finishes)
    assert cfg.load_settings()["TOTAL_BUDGET"] == 33.0
    assert taken == ["torn"]

    taken.clear()
    monkeypatch.setattr(cfg, "_acquire_settings_lock", lambda timeout=2.0: taken.append("broken") or None)
    isolated_settings.write_bytes(complete[:-1])  # undecodable for good (a hand edit)
    assert cfg.load_settings()["TOTAL_BUDGET"] == cfg.SETTINGS_DEFAULTS["TOTAL_BUDGET"]
    assert taken == ["broken"]

    # Windows: an open that meets a writer's replace is refused (a sharing violation): read again behind its lock.
    isolated_settings.write_bytes(complete)
    taken.clear()
    opened, real_open = [], pathlib.Path.open

    def refused_once(path, *args, **kwargs):
        if path == isolated_settings and not opened:
            opened.append(1)
            raise PermissionError(13, "The process cannot access the file")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", refused_once)
    monkeypatch.setattr(cfg, "_acquire_settings_lock", lambda timeout=2.0: taken.append("replacing") or None)
    assert cfg.load_settings()["TOTAL_BUDGET"] == 33.0 and taken == ["replacing"]
    isolated_settings.unlink()  # an absent document is no writer's: defaults, no lock
    taken.clear()
    assert cfg.load_settings()["TOTAL_BUDGET"] == cfg.SETTINGS_DEFAULTS["TOTAL_BUDGET"] and taken == []


def test_a_strict_read_tells_an_absent_document_from_an_unknown_one(isolated_settings, monkeypatch):
    """``load_settings(strict=True)`` (and ``skill_settings(strict=True)``, the skill reader over it) keeps the
    ordinary read's values and its single read behind the writer, but a present document that stays unreadable,
    undecodable or not an object is ``SettingsDocumentUnknown``, never defaults; absent is defaults. The ordinary
    read is unchanged. A key this tree mirrored into the environment never stands in for the document's value."""
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import SettingsDocumentUnknown, skill_settings

    taken = []
    monkeypatch.setattr(cfg, "_acquire_settings_lock", lambda timeout=2.0: taken.append("lock") or None)
    assert cfg.load_settings(strict=True)["TOTAL_BUDGET"] == cfg.SETTINGS_DEFAULTS["TOTAL_BUDGET"]  # absent
    _seed(isolated_settings, {**LEGACY_OWNER_DOCUMENT, "TELEGRAM_BOT_TOKEN": "1:a"})
    assert skill_settings(strict=True)["TELEGRAM_BOT_TOKEN"] == "1:a"
    complete = isolated_settings.read_bytes()
    # Every present document that is not one object (JSON null included) is read once more behind its writer,
    # then unknown; only a missing file is absent.
    for broken, behind in ((complete[:-1], ["lock"]), (b"\xff\xfe", ["lock"]), (b"[1, 2]", ["lock"]),
                           (b"null", ["lock"])):
        isolated_settings.write_bytes(broken)
        taken.clear()
        with pytest.raises(SettingsDocumentUnknown):
            cfg.load_settings(strict=True)
        assert taken == behind
        with pytest.raises(SettingsDocumentUnknown):
            skill_settings(strict=True)
        assert "TELEGRAM_BOT_TOKEN" not in cfg.load_settings()  # the ordinary read still falls back
    isolated_settings.write_bytes(complete)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "9:operator")  # not a SETTINGS_DEFAULTS key: no environment fallback
    _seed(isolated_settings, {**LEGACY_OWNER_DOCUMENT})
    assert "TELEGRAM_BOT_TOKEN" not in skill_settings(strict=True)


def test_the_owner_form_and_the_skills_share_one_strict_read_and_a_writer_never_retakes_its_lock(
        isolated_settings, monkeypatch):
    """The secret form's status (``_owner_settings_document(strict=True)``, outside the lock) reads a document a
    writer is replacing once more behind that writer, as a skill's strict read does, so both see the same value;
    a writer, which already holds the non-re-entrant lock, never asks for it again and refuses a document that
    stays unreadable with ``SettingsDocumentUnreadable`` (one family with ``SettingsDocumentUnknown``), its bytes
    untouched."""
    from ouroboros import config as cfg
    from ouroboros.gateway import owner_settings
    from ouroboros.settings_integrity import SettingsDocumentUnknown, skill_settings

    _seed(isolated_settings, {**LEGACY_OWNER_DOCUMENT, "TELEGRAM_BOT_TOKEN": "1:a"})
    complete = isolated_settings.read_bytes()
    taken = []

    def writer_finishes(timeout=2.0):  # the lock a writer holds until its bytes are complete
        taken.append("lock")
        isolated_settings.write_bytes(complete)
        return 99

    monkeypatch.setattr(cfg, "_acquire_settings_lock", writer_finishes)
    monkeypatch.setattr(cfg, "_release_settings_lock", lambda fd: None)
    for reader in (lambda: owner_settings._owner_settings_document(strict=True), lambda: skill_settings(strict=True)):
        isolated_settings.write_bytes(complete[:-1])  # torn mid-replace
        taken.clear()
        assert reader()["TELEGRAM_BOT_TOKEN"] == "1:a" and taken == ["lock"]

    held = []
    monkeypatch.setattr(cfg, "_acquire_settings_lock", lambda timeout=2.0: held.append("lock") or 99)
    broken = complete[:-1]
    isolated_settings.write_bytes(broken)
    with pytest.raises(owner_settings.SettingsDocumentUnreadable) as refused:
        owner_settings._owner_update_settings(lambda current: {**current, "TOTAL_BUDGET": 5})
    assert isinstance(refused.value, SettingsDocumentUnknown) and str(refused.value) == \
        owner_settings.UNREADABLE_SETTINGS_REFUSAL
    assert held == ["lock"] and isolated_settings.read_bytes() == broken  # its own lock only; nothing written
    with pytest.raises(owner_settings.SettingsDocumentUnreadable):
        owner_settings._owner_settings_document(strict=True)  # still torn behind the writer: unknown, not defaults
    assert "TELEGRAM_BOT_TOKEN" not in owner_settings._owner_settings_document()  # the ordinary read is unchanged
    isolated_settings.unlink()
    assert owner_settings._owner_settings_document(strict=True) == {}  # absent is new and empty
