"""A small script skill as a hub source installs it, for the suites that remove skills
(``tests/test_skill_uninstall_tombstone.py``, ``tests/test_desktop_agents_connections.py``)."""
from __future__ import annotations

from ouroboros import skill_loader

MANIFEST = (
    "---\nname: demo\ndescription: Retention fixture\nversion: \"1.0.0\"\n"
    "type: script\nruntime: python3\nscripts:\n  - name: check.py\n    description: Fixture\n---\n# Fixture\n"
)


def hub_install(monkeypatch, data_root):
    """A payload installed from a hub source: its files in the hub bucket plus its install record."""
    from ouroboros.skill_install_record import write_install_record

    payload = data_root / "skills" / "ouroboroshub" / "demo"
    (payload / "scripts").mkdir(parents=True, exist_ok=True)
    (payload / "SKILL.md").write_text(MANIFEST, encoding="utf-8")
    (payload / "scripts" / "check.py").write_text("print('fixture')\n", encoding="utf-8")
    write_install_record(data_root, "demo", {
        "source": {"id": "ouroboros-community", "kind": "hub", "name": "Ouroboros Community"},
        "release": {"version": "1.0.0", "digest": "0" * 64}, "basis": "review"})
    assert skill_loader.find_skill(data_root, "demo") is not None
