"""Optional Ouroboros server web UI origins linked to configured SSH engines (``ouroboros.remote_server_ui``)."""

from __future__ import annotations

import json
import os
import re

from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import config, remote_engines, remote_placement as placement, remote_server_ui as server_ui
from ouroboros.gateway import settings as settings_gw
from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from ouroboros.settings_scales import setting_effect

CONN_KEY = remote_engines.ENGINE_CONNECTIONS_KEY
TRUST_KEY = remote_engines.TRUST_KEY
WEB_KEY = server_ui.ENGINE_WEB_ORIGINS_KEY
DEFAULT_HOME = remote_engines.DEFAULT_ENGINE_HOME


def _target(ssh_host: str, *, engine_home: str = DEFAULT_HOME, store: str = "", principal: str = "") -> dict[str, str]:
    return {"ssh_host": ssh_host, "engine_home": engine_home, "store": store, "principal": principal}


def test_web_origins_setting_default_and_connection_row_compatibility():
    assert SETTINGS_DEFAULTS[WEB_KEY] == "{}"
    assert setting_effect(WEB_KEY) == "now"
    row = {"name": "vps", "label": "Lab VPS", "ssh_host": "vps.invalid", "trusted": True}
    rows, error = remote_engines.normalize_engine_connections([row])
    assert error == "" and len(rows) == 1
    # Connection rows remain strictly backward-compatible (no extra field added inside rows).
    assert remote_engines.normalize_engine_connections([{**row, "ui_origin": "https://vps.example"}])[1]


def test_normalize_web_origin_accepts_https_and_strict_loopback_http_only():
    assert server_ui.normalize_web_origin("https://VPS.Example:443/") == ("https://vps.example", "")
    assert server_ui.normalize_web_origin("  https://vps.example:8443  ") == ("https://vps.example:8443", "")
    assert server_ui.normalize_web_origin("http://127.0.0.1:19443/") == ("http://127.0.0.1:19443", "")
    assert server_ui.normalize_web_origin("http://localhost:80") == ("http://localhost", "")
    assert server_ui.normalize_web_origin("http://[::1]:19443") == ("http://[::1]:19443", "")

    for bad in (
        "",
        "   ",
        123,
        "not-a-url",
        "ssh://vps.example",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "http://192.168.1.20:8765",
        "http://10.0.0.5:8765",
        "http://vps.example",
        "http://localhost.:19443",
        "http://sub.localhost:19443",
        "http://sub.localhost.:19443",
        "http://127.evil.example:8765",
        "http://0177.0.0.1:8765",
        "http://127.1:8765",
        "https://user:pass@vps.example",
        "https://vps.example/projects/alpha",
        "https://vps.example/?ouro_new_project=1",
        "https://vps.example/#settings",
        "https://vps.example:0",
        "https://vps.example:99999",
        "https://vps.example\\evil",
        "https://vps.example\n",
        "https://vps.example\r",
        "https://vps.example\t",
        "\nhttps://vps.example",
    ):
        origin, error = server_ui.normalize_web_origin(bad)
        assert origin == "" and error, f"expected reject for {bad!r}"


def test_explicit_save_validates_full_target_identity_and_preserves_malformed_siblings():
    vps = {"name": "vps", "label": "Lab VPS", "ssh_host": "vps-alias"}
    lab = {"name": "lab", "label": "Lab GPU", "ssh_host": "lab-alias"}
    stored = {CONN_KEY: [vps, lab], WEB_KEY: json.dumps({"lab": "corrupt-sibling"})}

    # Valid save for untrusted vps succeeds with full 4-field target and preserves untouched malformed sibling for lab.
    body = {
        WEB_KEY: json.dumps({
            "vps": {"origin": "http://127.0.0.1:19443/", "target": _target("vps-alias")},
            "lab": "corrupt-sibling",
        }),
    }
    assert placement.placement_save_error(body, stored) == ("", "")
    saved_map = json.loads(body[WEB_KEY])
    assert saved_map["vps"] == {
        "origin": "http://127.0.0.1:19443",
        "target": _target("vps-alias"),
    }
    assert saved_map["lab"] == "corrupt-sibling"

    # Per-engine fail-closed read returns valid origin+binding for vps and empty for malformed lab.
    merged = {**stored, **body}
    origin, binding = server_ui.web_binding_for_row(vps, merged)
    assert origin == "http://127.0.0.1:19443"
    assert re.fullmatch(r"[0-9a-f]{16}", binding)
    assert server_ui.web_origin_for_row(vps, merged) == "http://127.0.0.1:19443"
    assert server_ui.web_binding_for_row(lab, merged) == ("", "")

    # Missing store/principal keys (incomplete target) is rejected.
    legacy_shape = {WEB_KEY: json.dumps({"vps": {"origin": "https://vps.example", "target": {"ssh_host": "vps-alias", "engine_home": DEFAULT_HOME}}})}
    assert placement.placement_save_error(legacy_shape, stored)[1] == "engine_web_origins_invalid"

    # Unknown engine is rejected.
    unknown = {WEB_KEY: json.dumps({"ghost": {"origin": "https://ghost.example", "target": _target("x")}})}
    assert placement.placement_save_error(unknown, stored)[1] == "engine_web_origins_invalid"

    # Target mismatch on ssh_host, engine_home, store, or principal is rejected.
    for wrong in (
        _target("other"),
        _target("vps-alias", engine_home="/srv/other"),
        _target("vps-alias", store="store-1", principal="SHA256:host-key-1/1000"),
    ):
        bad_target = {WEB_KEY: json.dumps({"vps": {"origin": "https://vps.example", "target": wrong}})}
        assert placement.placement_save_error(bad_target, stored)[1] == "engine_web_origins_target_mismatch"

    # Invalid URL is rejected.
    bad_url = {WEB_KEY: json.dumps({"vps": {"origin": "http://10.0.0.5:8765", "target": _target("vps-alias")}})}
    assert placement.placement_save_error(bad_url, stored)[1] == "engine_web_origins_invalid"


def test_label_or_enabled_edit_keeps_link_while_retarget_removal_untrust_and_retrust_rebind_prune(monkeypatch):
    vps = {"name": "vps", "label": "Lab VPS", "ssh_host": "vps-alias", "trusted": True}
    pair_a = {"store": "store-1", "principal": "SHA256:host-key-1/1000"}
    pair_b = {"store": "store-2", "principal": "SHA256:host-key-2/1000"}
    link = {"origin": "http://127.0.0.1:19443", "target": _target("vps-alias", **pair_a)}
    stored = {
        CONN_KEY: [vps],
        TRUST_KEY: json.dumps({"vps": pair_a}),
        WEB_KEY: json.dumps({"vps": link}),
    }

    # Label rename and enabled toggle keep the web origin intact (both trusted and untrusted).
    renamed = {CONN_KEY: [{**vps, "label": "Renamed VPS", "enabled": False}]}
    assert placement.placement_save_error(renamed, stored) == ("", "")
    assert WEB_KEY not in renamed

    untrusted_row = {"name": "vps", "label": "Lab VPS", "ssh_host": "vps-alias", "trusted": False}
    untrusted_stored = {
        CONN_KEY: [untrusted_row],
        WEB_KEY: json.dumps({"vps": {"origin": "https://vps.example", "target": _target("vps-alias")}}),
    }
    untrusted_renamed = {CONN_KEY: [{**untrusted_row, "label": "Renamed", "enabled": False}]}
    assert placement.placement_save_error(untrusted_renamed, untrusted_stored) == ("", "")
    assert WEB_KEY not in untrusted_renamed

    # Retargeting ssh_host prunes the web origin.
    retargeted_host = {CONN_KEY: [{**vps, "ssh_host": "other-host", "trusted": False}]}
    assert placement.placement_save_error(retargeted_host, stored) == ("", "")
    assert json.loads(retargeted_host[WEB_KEY]) == {}

    # Retargeting engine_home prunes the web origin.
    retargeted_home = {CONN_KEY: [{**vps, "engine_home": "/srv/other", "trusted": False}]}
    assert placement.placement_save_error(retargeted_home, stored) == ("", "")
    assert json.loads(retargeted_home[WEB_KEY]) == {}

    # Removing the engine prunes the web origin.
    removed = {CONN_KEY: []}
    assert placement.placement_save_error(removed, stored) == ("", "")
    assert json.loads(removed[WEB_KEY]) == {}

    # Untrusting a trusted engine immediately prunes its bound web origin.
    untrusted = {CONN_KEY: [{**vps, "trusted": False}]}
    assert placement.placement_save_error(untrusted, stored) == ("", "")
    assert json.loads(untrusted[WEB_KEY]) == {}

    # Direct trust rebind to a new proven (store, principal) prunes the web origin.
    monkeypatch.setattr(
        remote_engines,
        "published",
        lambda name: {"ssh_host": "vps-alias", "engine_home": DEFAULT_HOME, **pair_b} if name == "vps" else None,
    )
    rebound = {CONN_KEY: [dict(vps)], TRUST_KEY: json.dumps({"vps": pair_b})}
    assert placement.placement_save_error(rebound, stored) == ("", "")
    assert json.loads(rebound[WEB_KEY]) == {}

    # Two-step untrust -> retrust to a different (store, principal) cannot resurrect an old pair_a web origin.
    retrusted_with_stale_web = {
        CONN_KEY: [dict(vps)],
        TRUST_KEY: json.dumps({"vps": pair_b}),
        WEB_KEY: json.dumps({"vps": link}),
    }
    assert server_ui.web_binding_for_row(vps, retrusted_with_stale_web) == ("", "")
    view = placement.state_view(retrusted_with_stale_web)
    assert "ui_origin" not in view["engines"][0]
    assert "ui_binding" not in view["engines"][0]


def test_state_view_projects_validated_ui_origin_and_binding_only_for_matching_target(monkeypatch):
    pair_a = {"store": "store-1", "principal": "SHA256:host-key-1/1000"}
    pair_b = {"store": "store-2", "principal": "SHA256:host-key-2/1000"}
    vps = {"name": "vps", "label": "Lab VPS", "ssh_host": "vps-alias", "trusted": True}
    unlinked = {"name": "gpu", "label": "GPU Box", "ssh_host": "gpu-alias"}
    stale_host = {"name": "old", "label": "Old Box", "ssh_host": "new-host"}
    stale_trust = {"name": "rebound", "label": "Rebound Box", "ssh_host": "rebound-alias", "trusted": True}
    unbound = {"name": "unbound", "label": "Unbound Box", "ssh_host": "unbound-alias", "trusted": True}
    settings = {
        CONN_KEY: [vps, unlinked, stale_host, stale_trust, unbound],
        TRUST_KEY: json.dumps({"vps": pair_a, "rebound": pair_b}),
        WEB_KEY: json.dumps({
            "vps": {"origin": "http://127.0.0.1:19443", "target": _target("vps-alias", **pair_a)},
            "old": {"origin": "https://stale.example", "target": _target("old-host")},
            "rebound": {"origin": "https://rebound.example", "target": _target("rebound-alias", **pair_a)},
            "unbound": {"origin": "https://unbound.example", "target": _target("unbound-alias")},
        }),
    }
    counts = {"web": 0, "trust": 0}
    real_web, real_trust = server_ui._raw_web_origins, remote_engines.normalize_engine_trust
    monkeypatch.setattr(server_ui, "_raw_web_origins", lambda raw: (counts.__setitem__("web", counts["web"] + 1), real_web(raw))[1])
    monkeypatch.setattr(remote_engines, "normalize_engine_trust", lambda raw: (counts.__setitem__("trust", counts["trust"] + 1), real_trust(raw))[1])
    monkeypatch.setattr(config, "load_settings", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected disk read")))

    view = placement.state_view(settings)
    assert counts["web"] == 1
    trust_for_five = counts["trust"]
    by_name = {entry["name"]: entry for entry in view["engines"]}
    assert by_name["vps"]["ui_origin"] == "http://127.0.0.1:19443"
    assert re.fullmatch(r"[0-9a-f]{16}", by_name["vps"]["ui_binding"])
    assert by_name["unbound"]["ui_origin"] == "https://unbound.example" and by_name["unbound"]["trusted"] is False
    assert "ui_origin" not in by_name["gpu"] and "ui_binding" not in by_name["gpu"]
    assert "ui_origin" not in by_name["old"] and "ui_binding" not in by_name["old"]
    assert "ui_origin" not in by_name["rebound"] and "ui_binding" not in by_name["rebound"]

    # Changing the saved origin produces a distinct ui_binding digest; decode counts stay constant with 1 engine.
    updated_settings = {
        CONN_KEY: [vps],
        TRUST_KEY: settings[TRUST_KEY],
        WEB_KEY: json.dumps({
            "vps": {"origin": "https://vps.example", "target": _target("vps-alias", **pair_a)},
        }),
    }
    counts["web"] = counts["trust"] = 0
    updated_vps = placement.state_view(updated_settings)["engines"][0]
    assert counts == {"web": 1, "trust": trust_for_five}
    assert updated_vps["ui_origin"] == "https://vps.example"
    assert updated_vps["ui_binding"] != by_name["vps"]["ui_binding"]


def test_settings_api_roundtrip_cas_tokens_and_state_view(tmp_path, monkeypatch):
    from ouroboros import usage_store, utils
    from ouroboros.gateway import state as state_gw
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV
    from supervisor import queue as queue_mod
    from supervisor.active_activity import get_direct_activity_registry
    from tests._budget_pause_exact_helpers import _install_queue

    data_dir = tmp_path / "data"
    state_dir = data_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "logs").mkdir(parents=True, exist_ok=True)
    settings_path = state_dir / "settings.json"
    usage_store.migrate_from_journal(data_dir)
    _install_queue(data_dir, monkeypatch)

    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(config, "REPO_DIR", tmp_path / "no-checkout")
    monkeypatch.setattr(settings_gw, "DATA_DIR", data_dir)
    monkeypatch.setattr(queue_mod, "get_evolution_status_snapshot", lambda **_kwargs: {})
    monkeypatch.setattr(utils, "_RACY_NS", 0)
    monkeypatch.setattr(remote_engines, "retire", lambda name, reason="": False)
    monkeypatch.setattr(settings_gw, "_apply_settings_save_side_effects", lambda *_a, **_k: [])
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data_dir))
    env_keys = (CONN_KEY, TRUST_KEY, WEB_KEY, placement.NEW_SESSIONS_KEY, PROJECTED_SETTINGS_ENV, PROJECTED_PROPOSALS_ENV)
    saved_env = {k: os.environ.get(k) for k in env_keys}
    for k in env_keys:
        os.environ.pop(k, None)
    get_direct_activity_registry().clear()

    app = Starlette(routes=[
        Route("/api/settings", settings_gw.api_settings_get, methods=["GET"]),
        Route("/api/settings", settings_gw.api_settings_post, methods=["POST"]),
        Route("/api/state", state_gw.api_state, methods=["GET"]),
    ])
    app.state.drive_root = data_dir
    app.state.app_start = 0.0
    app.state.bind_host = "127.0.0.1"
    app.state.default_port = 8765
    app.state.port_file = state_dir / "server_port"

    try:
        with TestClient(app) as client:
            first = client.get("/api/settings")
            assert first.status_code == 200
            tokens = first.json()["_meta"]["tokens"]

            # 1. Create engine connection and default new-sessions placement via POST /api/settings.
            add_resp = client.post("/api/settings", json={
                CONN_KEY: json.dumps([{"name": "vps", "label": "Lab VPS", "ssh_host": "vps-alias"}]),
                placement.NEW_SESSIONS_KEY: "vps",
                "if_unchanged": {CONN_KEY: tokens[CONN_KEY]},
            })
            assert add_resp.status_code == 200, add_resp.text
            assert add_resp.json()["status"] == "saved"

            # 2. Read fresh CAS tokens and save bound web UI origin (projects mirror into os.environ).
            after_add = client.get("/api/settings")
            assert after_add.status_code == 200
            tokens2 = after_add.json()["_meta"]["tokens"]
            web_payload = json.dumps({
                "vps": {"origin": "http://127.0.0.1:19443/", "target": _target("vps-alias")},
            })
            link_resp = client.post("/api/settings", json={
                WEB_KEY: web_payload,
                "if_unchanged": {
                    CONN_KEY: tokens2[CONN_KEY],
                    TRUST_KEY: tokens2[TRUST_KEY],
                    WEB_KEY: tokens2[WEB_KEY],
                },
            })
            assert link_resp.status_code == 200, link_resp.text
            assert link_resp.json()["status"] == "saved"

            # 3. Verify GET /api/settings and real GET /api/state reflect canonicalized origin + ui_binding.
            after_link = client.get("/api/settings")
            assert after_link.status_code == 200
            saved_web = json.loads(after_link.json()[WEB_KEY])
            assert saved_web == {"vps": {"origin": "http://127.0.0.1:19443", "target": _target("vps-alias")}}
            state1 = client.get("/api/state")
            assert state1.status_code == 200, state1.text
            computers1 = state1.json()["computers"]
            assert computers1["new_sessions"] == "vps"
            assert len(computers1["engines"]) == 1
            assert computers1["engines"][0]["ui_origin"] == "http://127.0.0.1:19443"
            first_binding = computers1["engines"][0]["ui_binding"]
            assert re.fullmatch(r"[0-9a-f]{16}", first_binding)

            # 4. Stale CAS token is refused with 409 settings_changed_elsewhere and writes nothing.
            stale_resp = client.post("/api/settings", json={
                WEB_KEY: json.dumps({"vps": {"origin": "https://other.example", "target": _target("vps-alias")}}),
                "if_unchanged": {WEB_KEY: tokens2[WEB_KEY]},
            })
            assert stale_resp.status_code == 409
            assert stale_resp.json()["code"] == "settings_changed_elsewhere"
            assert stale_resp.json()["saved"] is False

            # 5. Update web origin and clear new_sessions while os.environ still holds stale mirrors;
            #    real GET /api/state must serve the committed snapshot, not stale process env.
            monkeypatch.setattr(settings_gw, "_apply_settings_to_env", lambda *_a, **_k: None)
            tokens3 = after_link.json()["_meta"]["tokens"]
            update_resp = client.post("/api/settings", json={
                WEB_KEY: json.dumps({"vps": {"origin": "https://vps.example/", "target": _target("vps-alias")}}),
                placement.NEW_SESSIONS_KEY: "",
                "if_unchanged": {CONN_KEY: tokens3[CONN_KEY], TRUST_KEY: tokens3[TRUST_KEY], WEB_KEY: tokens3[WEB_KEY]},
            })
            assert update_resp.status_code == 200, update_resp.text
            assert "127.0.0.1:19443" in (os.environ.get(WEB_KEY) or "")
            assert os.environ.get(placement.NEW_SESSIONS_KEY) == "vps"
            state2 = client.get("/api/state")
            assert state2.status_code == 200, state2.text
            computers2 = state2.json()["computers"]
            assert computers2["new_sessions"] == ""
            assert computers2["engines"][0]["ui_origin"] == "https://vps.example"
            assert computers2["engines"][0]["ui_binding"] != first_binding

            # 6. Retargeting ssh_host through POST /api/settings prunes the saved web origin cleanly
            #    even while os.environ still carries the stale address.
            tokens4 = client.get("/api/settings").json()["_meta"]["tokens"]
            repoint_resp = client.post("/api/settings", json={
                CONN_KEY: json.dumps([{"name": "vps", "label": "Lab VPS", "ssh_host": "moved-alias"}]),
                "if_unchanged": {CONN_KEY: tokens4[CONN_KEY], WEB_KEY: tokens4[WEB_KEY]},
            })
            assert repoint_resp.status_code == 200, repoint_resp.text
            assert json.loads(client.get("/api/settings").json()[WEB_KEY]) == {}
            pruned_state = client.get("/api/state")
            assert pruned_state.status_code == 200, pruned_state.text
            pruned_engine = pruned_state.json()["computers"]["engines"][0]
            assert "ui_origin" not in pruned_engine
            assert "ui_binding" not in pruned_engine
    finally:
        get_direct_activity_registry().clear()
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
