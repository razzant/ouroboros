import os

import pytest

from ouroboros.contracts.skill_payload_policy import (
    SKILL_PAYLOAD_CONTROL_FILENAMES,
    is_skill_control_plane_path,
    is_skill_owner_state_alias,
    is_skill_owner_state_target,
    resolve_constrained_payload_path,
)
from ouroboros.contracts.task_constraint import TaskConstraint, resolve_payload_path




def test_resolve_payload_path_legacy_wrapper_matches_policy(tmp_path):
    drive_root = tmp_path / "data"
    skill_root = drive_root / "skills" / "external" / "alpha"
    skill_root.mkdir(parents=True)
    constraint = TaskConstraint(
        mode="skill_repair",
        skill_name="alpha",
        payload_root="skills/external/alpha",
    )

    for path_text in (
        "plugin.py",
        "skills/external/alpha/plugin.py",
        "data/skills/external/alpha/plugin.py",
    ):
        assert resolve_payload_path(drive_root, constraint, path_text) == resolve_constrained_payload_path(
            drive_root,
            constraint,
            path_text,
        )


def test_owner_state_policy_matches_legacy_wrappers(tmp_path, monkeypatch):
    from ouroboros import config as cfg
    from ouroboros.gateway import files as gateway_files
    from ouroboros.tools import core

    data_root = tmp_path / "data"
    monkeypatch.setattr(cfg, "DATA_DIR", data_root, raising=True)

    for filename in ("deps.json", "review_job.json"):
        target = data_root / "State" / "Skills" / "weather" / filename
        assert is_skill_owner_state_target(target, data_root) is True
        assert core._is_skill_owner_state_target(target, data_root) is True
        assert gateway_files._is_skill_owner_state_target(target) is True
        assert gateway_files._is_owner_only_file(target) is True


def test_publication_receipt_is_owner_state_across_wrappers(tmp_path, monkeypatch):
    """The OuroborosHub publication receipt is owner state: filename, stem,
    case-variant paths, and every legacy wrapper must all agree."""
    from ouroboros import config as cfg
    from ouroboros.contracts.skill_payload_policy import (
        SKILL_OWNER_STATE_FILENAMES,
        SKILL_OWNER_STATE_STEMS,
    )
    from ouroboros.gateway import files as gateway_files
    from ouroboros.tools import core

    assert "ouroboroshub.json" in SKILL_OWNER_STATE_FILENAMES
    assert "ouroboroshub" in SKILL_OWNER_STATE_STEMS

    data_root = tmp_path / "data"
    monkeypatch.setattr(cfg, "DATA_DIR", data_root, raising=True)

    for parts in (("state", "skills"), ("State", "Skills")):
        target = data_root.joinpath(*parts) / "weather" / "ouroboroshub.json"
        assert is_skill_owner_state_target(target, data_root) is True
        assert core._is_skill_owner_state_target(target, data_root) is True
        assert gateway_files._is_skill_owner_state_target(target) is True
        assert gateway_files._is_owner_only_file(target) is True


def test_publication_receipt_hardlink_alias_is_owner_state(tmp_path, monkeypatch):
    from ouroboros import config as cfg
    from ouroboros.gateway import files as gateway_files

    data_root = tmp_path / "data"
    state_dir = data_root / "state" / "skills" / "weather"
    state_dir.mkdir(parents=True)
    record = state_dir / "ouroboroshub.json"
    record.write_text("{}", encoding="utf-8")
    alias = data_root / "memory" / "receipt-copy.json"
    alias.parent.mkdir(parents=True)
    try:
        os.link(record, alias)
    except OSError:
        pytest.skip("Hardlinks unavailable on this filesystem")
    monkeypatch.setattr(cfg, "DATA_DIR", data_root, raising=True)

    assert is_skill_owner_state_alias(alias, data_root) is True
    assert gateway_files._is_owner_only_file(alias) is True




def test_owner_state_alias_policy_matches_files_api(tmp_path, monkeypatch):
    from ouroboros import config as cfg
    from ouroboros.gateway import files as gateway_files

    data_root = tmp_path / "data"
    state_dir = data_root / "state" / "skills" / "weather"
    state_dir.mkdir(parents=True)
    review = state_dir / "review.json"
    review.write_text("{}", encoding="utf-8")
    alias = data_root / "memory" / "review-copy.json"
    alias.parent.mkdir(parents=True)
    try:
        os.link(review, alias)
    except OSError:
        pytest.skip("Hardlinks unavailable on this filesystem")
    monkeypatch.setattr(cfg, "DATA_DIR", data_root, raising=True)

    assert is_skill_owner_state_alias(alias, data_root) is True
    assert gateway_files._is_owner_only_file(alias) is True


def test_control_plane_policy_matches_core_wrapper(tmp_path):
    from ouroboros.tools.core import is_skill_control_plane_path as core_control_plane_path

    data_root = tmp_path / "data"
    payload = data_root / "skills" / "external" / "alpha"
    payload.mkdir(parents=True)
    sidecar = payload / ".self_authored.json"
    user_file = payload / "plugin.py"

    assert is_skill_control_plane_path(sidecar, data_root) is True
    assert core_control_plane_path(sidecar, data_root) is True
    assert is_skill_control_plane_path(payload / "node_modules" / "pkg.json", data_root) is True
    assert is_skill_control_plane_path(user_file, data_root) is False
    assert core_control_plane_path(user_file, data_root) is False


def test_control_plane_policy_catches_hardlink_alias_outside_payload(tmp_path):
    data_root = tmp_path / "data"
    payload = data_root / "skills" / "external" / "alpha"
    payload.mkdir(parents=True)
    sidecar = payload / ".self_authored.json"
    sidecar.write_text("{}", encoding="utf-8")
    alias = data_root / "memory" / "payload-sidecar-copy.json"
    alias.parent.mkdir(parents=True)
    try:
        os.link(sidecar, alias)
    except OSError:
        pytest.skip("Hardlinks unavailable on this filesystem")

    assert is_skill_control_plane_path(alias, data_root) is True


def test_control_plane_policy_catches_hardlink_alias_inside_payload(tmp_path):
    data_root = tmp_path / "data"
    payload = data_root / "skills" / "external" / "alpha"
    payload.mkdir(parents=True)
    sidecar = payload / ".self_authored.json"
    sidecar.write_text("{}", encoding="utf-8")
    alias = payload / "payload-sidecar-copy.json"
    try:
        os.link(sidecar, alias)
    except OSError:
        pytest.skip("Hardlinks unavailable on this filesystem")

    assert is_skill_control_plane_path(alias, data_root) is True


def test_payload_sidecars_use_shared_control_filenames():
    from ouroboros.contracts.skill_payload_policy import is_skill_payload_control_filename

    for filename in SKILL_PAYLOAD_CONTROL_FILENAMES:
        assert is_skill_payload_control_filename(filename) is True
    assert is_skill_payload_control_filename("plugin.py") is False


def test_host_grant_receipts_are_control_state_not_part_of_a_skills_state(tmp_path):
    from ouroboros.contracts.skill_payload_policy import (
        is_skill_control_plane_path, is_skill_owner_state_target, skill_grant_receipts_path, skill_state_dir_path,
    )

    root = tmp_path / "data"
    receipt = skill_grant_receipts_path(root)
    assert is_skill_owner_state_target(receipt, root)
    assert is_skill_control_plane_path(receipt.with_suffix(".json.lock"), root)
    assert is_skill_control_plane_path(receipt.with_name(f".{receipt.name}.tmp.fixture"), root)
    assert not is_skill_control_plane_path(skill_state_dir_path(root, "fixture") / receipt.name, root)


@pytest.mark.parametrize(
    ("rel_path", "expected"),
    [
        ("state/sign_in", True),
        ("state/sign_in/clients.json", True),
        ("state/sign_in/clients.lock", True),
        ("state/sign_in/grants/demo_skill/demo_svc/pending.json", True),
        ("State/Sign_In/grants/demo_skill/demo_svc/a-0123456789abcdef0123.json", True),
        ("state/sign_in/../memory/clients.json", False),
        ("clients.json", False),
        ("pending.json", False),
        ("memory/clients.json", False),
        ("skills/external/demo_skill/clients.json", False),
        ("state/skills/demo_skill/clients.json", False),
        ("state/skills/demo_skill/sign_in_withdrawn.json", False),
    ],
)
def test_sign_in_state_path_classification_table(tmp_path, rel_path, expected):
    from ouroboros.tools import core_secret_paths

    data_root = tmp_path / "data"
    target = data_root.joinpath(*rel_path.split("/"))
    assert is_skill_owner_state_target(target, data_root) is expected
    assert is_skill_control_plane_path(target, data_root) is expected
    assert core_secret_paths._is_runtime_secret_data_path(rel_path) is expected
    assert core_secret_paths._is_runtime_secret_data_path(rel_path, include_owner_state=False) is expected


def test_starter_landing_journal_is_owner_state_across_wrappers(tmp_path, monkeypatch):
    """A post-Reset starter landing's journal names the install record a retry writes: filename, stem,
    case-variant paths and every wrapper treat it as owner state."""
    from ouroboros import config as cfg
    from ouroboros.contracts.skill_payload_policy import SKILL_OWNER_STATE_FILENAMES, SKILL_OWNER_STATE_STEMS
    from ouroboros.gateway import files as gateway_files
    from ouroboros.skill_install_record import install_record_path
    from ouroboros.skill_install_record import starter_landing_paths
    from ouroboros.tools import core

    assert "starter_landing.json" in SKILL_OWNER_STATE_FILENAMES
    assert "starter_landing" in SKILL_OWNER_STATE_STEMS
    data_root = tmp_path / "data"
    monkeypatch.setattr(cfg, "DATA_DIR", data_root, raising=True)
    journal, _pin = starter_landing_paths(data_root, data_root / "skills" / "native" / "weather")
    assert journal.parent == install_record_path(data_root, "weather").parent
    for parts in (("state", "skills"), ("State", "Skills")):
        target = data_root.joinpath(*parts) / "weather" / journal.name
        assert is_skill_owner_state_target(target, data_root) is True
        assert core._is_skill_owner_state_target(target, data_root) is True
        assert gateway_files._is_skill_owner_state_target(target) is True
        assert gateway_files._is_owner_only_file(target) is True
