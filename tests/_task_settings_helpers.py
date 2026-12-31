"""A sealed settings install and its owner writer for route and snapshot tests."""

import json
from threading import Event

import pytest

from ouroboros import config
from tests._socket_seal import block_network_except_socketpair


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    # Env alone does not rebind already imported supervisor writers.
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV
    from supervisor import git_ops, queue, state, workers

    root = tmp_path / "app"
    data, repo = root / "data", root / "repo"
    data.mkdir(parents=True)
    repo.mkdir()
    for name, value in (("APP_ROOT", root), ("DATA_DIR", data),
                        ("REPO_DIR", repo), ("SETTINGS_PATH", data / "settings.json"),
                        ("HOME", root / "home")):
        monkeypatch.setattr(config, name, value)
    for key in set(config.SETTINGS_DEFAULTS) | set(config.RETIRED_SETTING_KEYS) | set(config.RETIRED_COMMA_LIST_SETTING_KEYS):
        monkeypatch.delenv(key, raising=False)
    # The new install inherits neither the values nor the projection records describing them.
    for key in (config.SETTINGS_INTEGRITY_ENV, PROJECTED_SETTINGS_ENV, PROJECTED_PROPOSALS_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACK", raising=False)
    monkeypatch.setenv("OUROBOROS_APP_ROOT", str(root))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(config.SETTINGS_PATH))
    monkeypatch.setenv("OUROBOROS_REPO_DIR", str(repo))
    state.init(data)  # the global limit resolves to the product default: no saved TOTAL_BUDGET, none in the env
    # Each test admits work to its own queue. Restoring references cannot undo appends to a shared list.
    queue.init_queue_refs([], {}, {"value": 0})
    queue.init(data)
    for module in (git_ops, workers):
        monkeypatch.setattr(module, "DRIVE_ROOT", data)
        monkeypatch.setattr(module, "REPO_DIR", repo)

    def no_network(*args, **kwargs):
        raise AssertionError("Snapshot regressions must never contact a provider")

    block_network_except_socketpair(monkeypatch, no_network)
    yield data


@pytest.fixture
def assisted_update(tmp_path, monkeypatch):
    """An assisted Update that has not committed, from a body that reads no bound tiers. It stands beside this test's
    settings over a checkout folder of its own, never the repository under test: request it after them.
    ``write(head=..., **marker)`` replaces its marker and returns the transaction."""
    from ouroboros import git_observation, server_process, settings_tier_boot
    from ouroboros.gateway import update_progress
    from supervisor import git_ops, update_merge

    previous, checkout = "c" * 40, tmp_path / "assisted-checkout"
    (checkout / ".git").mkdir(parents=True)
    for module, name, value in (
            (git_ops, "REPO_DIR", checkout), (git_ops, "DRIVE_ROOT", config.DATA_DIR),
            (update_merge, "_update_tx_marker_path", lambda: config.DATA_DIR / "update-transaction.json"),
            (update_merge, "_unrecorded_assisted_hold", None),
            (server_process, "server_source_baseline", lambda: previous),
            (git_observation, "read_target_files", lambda _repo, _commit, paths: dict.fromkeys(paths)),
            (settings_tier_boot, "_pending", None), (settings_tier_boot, "_reader_cache", {}),
            (settings_tier_boot, "_recoveries", {}),
            (update_progress, "_boot_owner", None), (update_progress, "_boot_settled", Event()),
            (update_progress, "_boot_deferred", []), (update_progress, "notify_changed", lambda: None)):
        monkeypatch.setattr(module, name, value)

    def write(*, head=previous, **marker):
        transaction = {"phase": "assisted_resolution", "attempt_id": "first", "pre_update_sha": previous,
                       "task_id": "resolver", **marker}
        (checkout / ".git" / "HEAD").write_text(head + "\n", encoding="utf-8")
        update_merge._update_tx_marker_path().write_text(json.dumps(transaction), encoding="utf-8")
        return transaction

    write()
    return write


def save_owner(values):
    from ouroboros.gateway.owner_settings import _owner_write_settings

    _owner_write_settings(values, authored_keys=tuple(values),
                          allow_context_lowering=True, allow_safety_lowering=True)


def save_role_choices(choices, *, main_ultrafast=False, **edits):
    """Give a synthetic document the writer's companion, keeping unchanged connection revisions."""
    from ouroboros import provider_connections as pc
    from ouroboros.settings_integrity import read_settings_json_strict

    path = config.SETTINGS_PATH
    before = read_settings_json_strict(path)
    after = {**before, **edits}
    revisions = pc.plan_connection_revisions(pc.settings_snapshot(), before, after)["after"]
    path.write_bytes(config.serialize_settings(after).encode("utf-8"))
    proofs = {row: pc.fast_payer(place, revisions=revisions, settings=after, document=after)
              for row, place in choices.items()}
    if main_ultrafast:
        from ouroboros.model_slots import ProfileUltrafast

        proofs["main"] = ProfileUltrafast.proof(after, revisions=revisions, document=after)
    assert all(proofs.values())
    pc.record_connection_revisions(after, revisions, role_fast=proofs)
    assert pc.recorded_role_fast(pc.settings_snapshot()) == proofs
    return proofs
