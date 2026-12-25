"""One-time, locked disk migration; later changes are independent."""
import json
from unittest.mock import ANY

import pytest


@pytest.fixture
def install(tmp_path, monkeypatch):
    from ouroboros import config
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    for key in config.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    return config


@pytest.mark.parametrize("old", [None, "light", "full"])
def test_existing_install_copies_once_persisted_and_audited(install, old):
    cfg = install
    cfg.SETTINGS_PATH.write_text(json.dumps({} if old is None else {"OUROBOROS_SAFETY_MODE": old}))
    old = old or "full"
    before = cfg.SETTINGS_PATH.read_bytes()
    assert cfg.load_settings()["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == old  # an ordinary read: in memory alone
    assert cfg.SETTINGS_PATH.read_bytes() == before
    first = cfg.load_settings(migrate=True)  # the boot's read persists the upgrade
    assert first["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == old
    saved = json.loads(cfg.SETTINGS_PATH.read_text())
    assert saved["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == old
    saved["OUROBOROS_SAFETY_MODE"] = "full" if old != "full" else "off"
    cfg.SETTINGS_PATH.write_text(json.dumps(saved))
    assert cfg.load_settings()["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == old
    events = [json.loads(line) for line in (cfg.DATA_DIR / "logs/events.jsonl").read_text().splitlines()]
    assert len([e for e in events if e["type"] == "safety_settings_migration"]) == 1
    assert events[0]["actor"] == "migration"
    assert events[0]["value"] == old


@pytest.mark.parametrize("document", [{}, {"TOTAL_BUDGET": 71.0}])
def test_owner_raw_read_does_not_author_absent_coverage(install, document):
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw

    install.SETTINGS_PATH.write_text(json.dumps(document))
    before = install.SETTINGS_PATH.read_bytes()
    for _ in range(2):
        normalized = {}
        effective = _owner_read_settings_raw(document_out=normalized)
        assert normalized == document
        assert effective["OUROBOROS_SAFETY_MODE"] == effective["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "full"
    assert install.SETTINGS_PATH.read_bytes() == before
    assert not (install.DATA_DIR / "logs/events.jsonl").exists()


@pytest.mark.parametrize("document", [["x"], "text", 5])
def test_owner_safety_decision_refuses_a_non_object_settings_document(install, document):
    """A present document that is not an object is never a new one: the decision is refused typed and
    the bytes stay; only an absent document is created (``owner_settings.SettingsDocumentUnreadable``)."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway.safety_settings import api_owner_safety_mode

    install.SETTINGS_PATH.write_text(json.dumps(document))
    before = install.SETTINGS_PATH.read_bytes()
    app = Starlette(routes=[Route("/api/owner/safety-mode", api_owner_safety_mode, methods=["POST"])])
    app.state.drive_root = install.DATA_DIR
    with TestClient(app) as client:
        refused = client.post("/api/owner/safety-mode", json={"kind": "consciousness", "mode": "light"})
        assert refused.status_code == 409 and refused.json()["code"] == "settings_unreadable"
        assert refused.json()["saved"] is False and install.SETTINGS_PATH.read_bytes() == before
        install.SETTINGS_PATH.unlink()
        response = client.post("/api/owner/safety-mode", json={"kind": "consciousness", "mode": "light"})
    assert response.status_code == 200 and response.json() == {"ok": True, "safety_mode": "light", "changes": {
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": {"old": "full", "new": "light", "old_absent": True, "token": ANY}}}
    assert json.loads(install.SETTINGS_PATH.read_text())["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "light"


def test_a_new_install_reads_light_and_a_file_without_a_readable_level_reads_full(install, monkeypatch):
    """No settings file: owner work ``light``, own life ``full``, and reading writes nothing. A file that holds no
    level, a level that is no word of the scale (a typo, a blank) and a file that cannot be read (bytes that are not
    UTF-8, text that is not JSON) read ``full`` on both axes and stay as they were; so does a forwarded typo."""
    cfg = install
    settings = cfg.load_settings()
    assert (settings["OUROBOROS_SAFETY_MODE"], settings["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"]) == ("light", "full")
    assert (cfg.get_safety_mode(), cfg.get_safety_mode("consciousness")) == ("light", "full")
    assert not cfg.SETTINGS_PATH.exists()
    axes = ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE")
    for key in axes:
        monkeypatch.setenv(key, "lite")
    assert (cfg.get_safety_mode(), cfg.get_safety_mode("consciousness")) == ("full", "full")
    for key in axes:
        monkeypatch.delenv(key)
    for raw in (b"{}", json.dumps(dict(zip(axes, ("lite", "")))).encode(), b"\xff\xfe{}", b"{broken"):
        cfg.SETTINGS_PATH.write_bytes(raw)
        assert (cfg.get_safety_mode(), cfg.get_safety_mode("consciousness")) == ("full", "full"), raw
        cfg.load_settings()
        assert cfg.SETTINGS_PATH.read_bytes() == raw


def test_explicit_new_key_is_not_overwritten_and_is_disk_authored(install, monkeypatch):
    cfg = install
    cfg.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}))
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    assert cfg.load_settings()["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "full"
    assert not (cfg.DATA_DIR / "logs/events.jsonl").exists()


LAUNCH_TIERS = pytest.mark.parametrize("launch_tiers", [None, '{"main": "standard"}'], ids=["no-launch-tiers", "launch-tiers"])


@LAUNCH_TIERS  # launch tiers take the guard's effective path: coverage is still judged from the documents
@pytest.mark.parametrize("forwarded", [None, "off", "light"], ids=["no-variable", "owner-variable", "owner-variable-light"])
@pytest.mark.parametrize("writer", ["save_settings", "owner_field", "factory_spelled"])
def test_the_write_that_creates_the_file_saves_the_new_install_levels(install, monkeypatch, writer, forwarded,
                                                                       launch_tiers):
    """Once a file exists an absent owner level reads ``full``, so the first save of anything saves the new install's
    ``light`` beside own life ``full``, and the next starts read what it saved with no upgrade to persist. An
    operator's ``OUROBOROS_SAFETY_MODE`` keeps deciding: the owner key stays out, also when a program names the
    factory level in another spelling, and no level is copied from it or from own life's variable."""
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document

    cfg = install
    if launch_tiers:
        monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", launch_tiers)
    if forwarded:
        monkeypatch.setenv("OUROBOROS_SAFETY_MODE", forwarded)
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "light")  # own life is saved Full whatever this says
    if writer == "save_settings":
        cfg.save_settings({"TOTAL_BUDGET": 25.0})
    elif writer == "factory_spelled":  # the factory level in a program's own spelling is no choice of its own
        cfg.save_settings({"TOTAL_BUDGET": 25.0, "OUROBOROS_SAFETY_MODE": " Light "})
    else:
        _owner_update_settings(fields_on_saved_document({"TOTAL_BUDGET": 25.0}))
    monkeypatch.delenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE")  # a start projects the saved level over it
    saved = json.loads(cfg.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert (saved.get("OUROBOROS_SAFETY_MODE"), saved["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"]) == (
        None if forwarded else "light", "full")
    for _ in range(2):  # two starts: the boot's locked read
        assert cfg.load_settings(migrate=True)["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "full"
        assert (cfg.get_safety_mode(), cfg.get_safety_mode("consciousness")) == (forwarded or "light", "full")
    assert json.loads(cfg.SETTINGS_PATH.read_text(encoding="utf-8")) == saved
    assert not (cfg.DATA_DIR / "logs/events.jsonl").exists()


@LAUNCH_TIERS
def test_a_non_owner_save_cannot_move_the_level_a_new_or_keyless_install_reads(install, monkeypatch, launch_tiers):
    """The level in force is the baseline. On a new install it is ``light``: ``off`` is a refused lowering, ``full``
    an owner-only change of the Supervisor, nothing written, while naming ``light`` lands. A file that omits the level
    reads ``full``, so ``light`` is a refused lowering there."""
    from ouroboros.safety_config import SupervisorOwnerRefusal

    cfg = install
    if launch_tiers:
        monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", launch_tiers)
    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_SAFETY_MODE": "off", "TOTAL_BUDGET": 10})
    with pytest.raises(SupervisorOwnerRefusal):
        cfg.save_settings({"OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"})
    assert not cfg.SETTINGS_PATH.exists()
    assert (cfg.get_safety_mode(), cfg.get_safety_mode("consciousness")) == ("light", "full")
    cfg.save_settings({"OUROBOROS_SAFETY_MODE": "light", "TOTAL_BUDGET": 10})
    assert json.loads(cfg.SETTINGS_PATH.read_text(encoding="utf-8"))["OUROBOROS_SAFETY_MODE"] == "light"
    cfg.SETTINGS_PATH.write_text(json.dumps({"TOTAL_BUDGET": 10}), encoding="utf-8")
    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_SAFETY_MODE": "light", "TOTAL_BUDGET": 10})


@pytest.mark.parametrize("document, expected", [
    (None, "full"), ({"OUROBOROS_SAFETY_MODE": "light"}, "light"),
    ({"OUROBOROS_SAFETY_MODE": "off"}, "off"),
], ids=["fresh", "legacy-light", "legacy-off"])
def test_colab_build_write_load_preserves_safety_coverage(install, document, expected):
    from ouroboros.colab_bootstrap import build_colab_settings, write_colab_settings

    cfg = install
    if document is not None:
        cfg.SETTINGS_PATH.write_text(json.dumps(document))
    before = cfg.SETTINGS_PATH.read_bytes() if cfg.SETTINGS_PATH.exists() else None
    built = build_colab_settings({"OPENAI_API_KEY": "fixture-openai-key"}, existing=document,
                                drive_document_present=document is not None)
    assert (cfg.SETTINGS_PATH.read_bytes() if cfg.SETTINGS_PATH.exists() else None) == before
    write_colab_settings(cfg.DATA_DIR, built)
    for reader in (lambda: json.loads(cfg.SETTINGS_PATH.read_text()), cfg.load_settings):
        assert reader()["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == expected
    # Changing owner coverage later must not make consciousness follow it again.
    saved = json.loads(cfg.SETTINGS_PATH.read_text())
    saved["OUROBOROS_SAFETY_MODE"] = "off" if expected != "off" else "full"
    cfg.SETTINGS_PATH.write_text(json.dumps(saved))
    assert cfg.load_settings()["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == expected


@pytest.mark.parametrize("decider", [None, "variable", "full", "light"],
                         ids=["no-variable", "owner-variable", "full-floor", "light-floor"])
@pytest.mark.parametrize("root", ["own", "foreign"])
def test_a_first_colab_launch_saves_the_new_install_levels(install, monkeypatch, tmp_path, request, root, decider):
    """A new Drive document gets what every creating write saves: own life ``full`` and owner work ``light``, unless
    the notebook's ``OUROBOROS_SAFETY_MODE`` or a ``full`` floor decides it and the key stays out; under a ``light``
    floor the pair outlives the next start's locked read. Another root is written without the prologue, so the
    builder keeps the rule itself, and a rerun leaves the level to the variable again unless Drive saved one since."""
    from ouroboros import deployment_policy
    from ouroboros.colab_bootstrap import build_colab_settings, write_colab_settings

    if decider == "variable":
        monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    elif decider:  # a deployment's floor, named as its launch names it
        policy = tmp_path / "admin" / "deployment-policy.json"
        policy.parent.mkdir()
        policy.write_text(json.dumps({"version": 1, "safety": {"min_coverage": decider}}), encoding="utf-8")
        monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    deployment_policy.reset_for_tests()
    request.addfinalizer(deployment_policy.reset_for_tests)
    secrets = {"OPENAI_API_KEY": "fixture-openai-key"}
    root_dir = install.DATA_DIR if root == "own" else tmp_path / "drive"
    path = write_colab_settings(root_dir, build_colab_settings(secrets, drive_document_present=False))
    for _ in range(2):  # as written, then after the next start's locked read
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert (saved.get("OUROBOROS_SAFETY_MODE"), saved["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"]) == (
            "light" if decider in (None, "light") else None, "full")
        install.load_settings(migrate=True)
    if decider == "variable":  # a rerun, then one over a level saved on Drive since
        for choice in (None, "light"):
            drive = json.loads(path.read_text(encoding="utf-8"))
            if choice:
                drive["OUROBOROS_SAFETY_MODE"] = choice
                path.write_text(json.dumps(drive), encoding="utf-8")
            write_colab_settings(root_dir, build_colab_settings(secrets, existing=drive, drive_document_present=True))
            assert json.loads(path.read_text(encoding="utf-8")).get("OUROBOROS_SAFETY_MODE") == choice


@pytest.mark.parametrize("old", ["light", "off"])
def test_owner_raw_read_and_incidental_write_preserve_legacy_coverage(install, old):
    from ouroboros.gateway.owner_settings import _owner_read_settings_raw, _owner_update_settings, fields_on_saved_document

    cfg = install
    cfg.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_SAFETY_MODE": old}))
    before = cfg.SETTINGS_PATH.read_bytes()
    assert _owner_read_settings_raw()["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == old
    assert cfg.SETTINGS_PATH.read_bytes() == before
    _owner_update_settings(fields_on_saved_document({"TOTAL_BUDGET": 71.0}))
    assert cfg.load_settings()["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == old


@pytest.mark.parametrize("override", [None, "minimax::owner-checker"])
@pytest.mark.parametrize("saved_pin", ["minimax::saved-checker", ""], ids=["saved-pin", "saved-blank"])
def test_colab_saved_safety_pin_and_explicit_override_survive_write_load(install, override, saved_pin):
    from ouroboros.colab_bootstrap import build_colab_settings, write_colab_settings

    models = {} if override is None else {"OUROBOROS_MODEL_SAFETY": override}
    built = build_colab_settings({"MINIMAX_API_KEY": "fixture-key"}, models=models,
                                existing={"OUROBOROS_MODEL_SAFETY": saved_pin})
    write_colab_settings(install.DATA_DIR, built)
    assert install.load_settings()["OUROBOROS_MODEL_SAFETY"] == (override or saved_pin)


@pytest.mark.parametrize("document", [
    {}, {"OUROBOROS_SAFETY_MODE": "light"},
    {"OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"},
])
def test_raw_migration_never_authorizes_a_new_coverage_lowering(install, monkeypatch, document):
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document

    install.SETTINGS_PATH.write_text(json.dumps(document))
    before = install.SETTINGS_PATH.read_bytes()
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    with pytest.raises(PermissionError, match="OUROBOROS_CONSCIOUSNESS_SAFETY_MODE lowering refused"):
        _owner_update_settings(fields_on_saved_document({"OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}))
    assert install.SETTINGS_PATH.read_bytes() == before


@pytest.mark.parametrize("pinned", [False, True], ids=["without-lock", "pinned-snapshot"])
def test_raw_migration_is_read_only_without_persistence_authority(install, monkeypatch, pinned):
    import hashlib

    install.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_SAFETY_MODE": "light"}))
    before = install.SETTINGS_PATH.read_bytes()
    if pinned:
        monkeypatch.setenv("OUROBOROS_SETTINGS_SHA256", hashlib.sha256(before).hexdigest())
    for _ in range(2):
        loaded = install.load_settings_lock_held(_settings_lock_held=False)
        assert loaded["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "light"
    assert install.SETTINGS_PATH.read_bytes() == before
    assert not (install.DATA_DIR / "logs/events.jsonl").exists()
