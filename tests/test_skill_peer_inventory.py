from __future__ import annotations

import dataclasses
import json
import os
import shutil

import pytest

from ouroboros import skill_loader
from ouroboros import skill_peer_inventory as peer_inventory
from ouroboros.contracts import skill_manifest
from ouroboros.skill_loader import save_enabled
from ouroboros.skill_peer_inventory import discover_skill_peers


def _manifest(name: str, *, conflicts=()) -> str:
    conflict_text = "[" + ", ".join(json.dumps(item) for item in conflicts) + "]"
    return (
        "---\n"
        f"name: {name}\n"
        "description: peer fixture\n"
        "version: 1.0.0\n"
        "type: instruction\n"
        f"conflicts: {conflict_text}\n"
        "---\n"
        "body\n"
    )


def test_explicit_locations_keep_membership_but_refresh_peer_facts_without_rediscovery(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    for name, conflicts in (("alpha", ("beta",)), ("beta", ())):
        (drive / "skills" / name).mkdir(parents=True)
        (drive / "skills" / name / "SKILL.md").write_text(_manifest(name, conflicts=conflicts), encoding="utf-8")
        save_enabled(drive, name, True)
    walked = {peer.name: (peer.enabled, peer.conflicts) for peer in discover_skill_peers(drive, repo_path="")}
    assert walked == {"alpha": (True, ("beta",)), "beta": (True, ())}
    real_inventory = skill_loader._skill_location_inventory
    snapshot = real_inventory(drive, repo_path="")
    assert [candidate.name for candidate in snapshot] == ["alpha", "beta"]
    # Change membership, a declaration and a switch after taking the snapshot.
    (drive / "skills" / "gamma").mkdir()
    (drive / "skills" / "gamma" / "SKILL.md").write_text(_manifest("gamma", conflicts=("alpha",)), encoding="utf-8")
    (drive / "skills" / "beta" / "SKILL.md").write_text(_manifest("beta", conflicts=("alpha",)), encoding="utf-8")
    save_enabled(drive, "alpha", False)
    save_enabled(drive, "gamma", True)

    def unexpected(*args, **kwargs):
        raise AssertionError("explicitly given locations must not fall back to discovery")

    monkeypatch.setattr(skill_loader, "_skill_location_inventory", unexpected)
    monkeypatch.setattr(peer_inventory, "_skill_location_inventory", unexpected)
    # Reuse snapshot membership with fresh facts before an empty read clears held facts.
    shared = discover_skill_peers(drive, repo_path="", locations=snapshot)
    assert {peer.name: (peer.enabled, peer.conflicts) for peer in shared} == {
        "alpha": (False, ("beta",)), "beta": (True, ("alpha",))}
    narrow = peer_inventory.discover_conflict_peers(drive, "alpha", repo_path="", locations=snapshot)
    assert [(peer.name, peer.enabled, peer.conflicts) for peer in narrow] == [("beta", True, ("alpha",))]
    assert peer_inventory.discover_conflict_peers(drive, "beta", repo_path="", locations=snapshot) == ()
    resolved = [(skill.name, skill.enabled, skill.conflicts) for name in ("alpha", "beta", "gamma")
                for skill in skill_loader.discover_skill_identity(drive, name, repo_path="", locations=snapshot)]
    assert resolved == [("alpha", False, ("beta",)), ("beta", True, ("alpha",))]
    assert [candidate.name for candidate in real_inventory(drive, repo_path="")] == ["alpha", "beta", "gamma"]
    assert skill_loader.discover_skill_identity(drive, "alpha", repo_path="", locations=()) == []
    assert discover_skill_peers(drive, repo_path="", locations=()) == ()
    assert peer_inventory.discover_conflict_peers(drive, "alpha", repo_path="", locations=()) == ()
    assert skill_loader.discover_skill_identity(tmp_path, "missing", locations=()) == []
    assert discover_skill_peers(tmp_path, locations=()) == ()


def _counted(monkeypatch):
    peer_inventory._HELD_FACTS.clear()  # a new process starts empty
    reads, parses = [], []
    real_read, real_parse = peer_inventory._manifest_text_for_dir, peer_inventory.parse_skill_manifest_text
    monkeypatch.setattr(peer_inventory, "_manifest_text_for_dir", lambda d: reads.append(d) or real_read(d))
    monkeypatch.setattr(peer_inventory, "parse_skill_manifest_text", lambda t: parses.append(t) or real_parse(t))
    return reads, parses


def test_identical_peer_text_is_parsed_once_and_an_equal_size_edit_is_seen_at_once(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    (drive / "skills" / "alpha").mkdir(parents=True)
    manifest = drive / "skills" / "alpha" / "SKILL.md"
    manifest.write_text(_manifest("alpha", conflicts=("beta_1",)), encoding="utf-8")
    save_enabled(drive, "alpha", True)
    reads, parses = _counted(monkeypatch)

    def conflicts():
        (peer,) = discover_skill_peers(drive, repo_path="")
        return peer.conflicts

    assert conflicts() == conflicts() == ("beta_1",)
    assert (len(reads), len(parses)) == (2, 1)  # the bytes are read every time
    stat, raw = manifest.stat(), manifest.read_bytes()
    manifest.write_bytes(raw.replace(b"beta_1", b"gamma1"))
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert manifest.stat().st_size == stat.st_size and manifest.stat().st_mtime_ns == stat.st_mtime_ns
    assert conflicts() == ("gamma1",)
    assert (len(reads), len(parses)) == (3, 2)


def test_a_failed_peer_parse_is_attempted_again_and_never_stored(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    (drive / "skills" / "broken").mkdir(parents=True)
    manifest = drive / "skills" / "broken" / "SKILL.md"
    manifest.write_text("---\nname: [\n---\n", encoding="utf-8")
    _reads, parses = _counted(monkeypatch)
    for _ in range(2):
        (peer,) = discover_skill_peers(drive, repo_path="")
        assert peer.manifest_error == "SkillManifestError" and not peer.enabled and not peer.conflicts
    assert len(parses) == 2 and peer_inventory._HELD_FACTS[(str(drive), "")] == {}
    manifest.write_text(_manifest("broken"), encoding="utf-8")
    (peer,) = discover_skill_peers(drive, repo_path="")
    assert not peer.manifest_error


def _held(drive, repo_path=""):
    return peer_inventory._HELD_FACTS[(str(drive), repo_path)]


def test_held_facts_are_frozen_and_read_the_host_platform_at_each_call(tmp_path, monkeypatch):
    """A launcher seed for darwin (``skills/native`` with its marker) is a peer only while the host is darwin, from
    one parse of its unchanged text; an ordinary folder declaring the same ``os`` stays a peer on any host."""
    drive = tmp_path / "drive"
    native = drive / "skills" / "native"
    for name in ("seed", "plain"):
        (native / name).mkdir(parents=True)
        (native / name / "SKILL.md").write_text(
            _manifest(name).replace("type: instruction\n", "type: instruction\nos: darwin\n"), encoding="utf-8")
    (native / "seed" / ".seed-origin").write_text("seeded_from=skills\n", encoding="utf-8")
    _reads, parses = _counted(monkeypatch)

    def peers_on(platform):
        monkeypatch.setattr(skill_manifest, "host_platform", lambda: platform)
        return {peer.name for peer in discover_skill_peers(drive, repo_path="")}

    assert peers_on("darwin") == {"seed", "plain"}
    assert peers_on("win32") == {"plain"}
    assert peers_on("darwin") == {"seed", "plain"}
    assert len(parses) == 2  # each text parsed once: the platform is read at each call, never held
    facts = {path.name: held for path, (_text, held) in _held(drive).items()}["seed"]
    assert (facts.os, facts.conflicts) == ("darwin", ())
    with pytest.raises(dataclasses.FrozenInstanceError):
        facts.conflicts = ("other",)
    assert (facts.os, facts.conflicts) == ("darwin", ())


def test_any_number_of_peers_is_parsed_once_and_each_location_keeps_only_its_current_text(tmp_path, monkeypatch):
    """#1217: 140 distinct texts outran the former 128 reused ones, so every observation parsed them all again.
    Now each is parsed once; an edit, a removal and a rename each leave only the current install held."""
    drive = tmp_path / "drive"
    names = [f"peer_{index:03d}" for index in range(140)]
    for name in names:
        (drive / "skills" / name).mkdir(parents=True)
        (drive / "skills" / name / "SKILL.md").write_text(_manifest(name), encoding="utf-8")
    reads, parses = _counted(monkeypatch)
    assert len(discover_skill_peers(drive, repo_path="")) == len(discover_skill_peers(drive, repo_path="")) == 140
    assert (len(reads), len(parses)) == (280, 140)  # every manifest read twice, each text parsed once
    edited, removed, renamed = (drive / "skills" / name for name in names[:3])
    (edited / "SKILL.md").write_text(_manifest(names[0], conflicts=("beta",)), encoding="utf-8")
    shutil.rmtree(removed)
    renamed.rename(renamed.with_name("peer_new"))
    parses.clear()
    peers = discover_skill_peers(drive, repo_path="")
    expected = {name: edited.parent.resolve() / name for name in (names[0], *names[3:], "peer_new")}
    assert sorted((peer.name, peer.skill_dir) for peer in peers) == sorted(expected.items())
    assert next(peer for peer in peers if peer.name == names[0]).conflicts == ("beta",)
    assert len(parses) == 2  # the edited text and the renamed location's text, nothing else
    assert set(_held(drive)) == set(expected.values())
    assert _held(drive)[expected[names[0]]][0] == (edited / "SKILL.md").read_text(encoding="utf-8")


def test_each_install_and_repository_spelling_keeps_its_own_facts_within_the_install_bound(tmp_path, monkeypatch):
    drive, checkout = tmp_path / "drive", tmp_path / "checkout"
    for root, name in ((drive / "skills", "alpha"), (checkout, "beta")):
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(_manifest(name), encoding="utf-8")
    _reads, parses = _counted(monkeypatch)
    for _ in range(3):  # alternating spellings list different locations; neither releases the other's facts
        assert {peer.name for peer in discover_skill_peers(drive, repo_path=str(checkout))} == {"alpha", "beta"}
        assert {peer.name for peer in discover_skill_peers(drive, repo_path="")} == {"alpha"}
    assert len(parses) == 3  # alpha under each spelling, beta once
    # Two installs with one canonical package name, the same repository argument and different declarations:
    # each keeps its own facts, and alternating between them parses neither again.
    twins = []
    for index, declared in enumerate(("beta", "gamma")):
        twin = tmp_path / f"twin_{index}"
        (twin / "skills" / "same").mkdir(parents=True)
        (twin / "skills" / "same" / "SKILL.md").write_text(_manifest("same", conflicts=(declared,)), encoding="utf-8")
        twins.append((twin, declared))
    for _ in range(2):
        for twin, declared in twins:
            assert [(peer.name, peer.conflicts) for peer in discover_skill_peers(twin, repo_path="")] == [
                ("same", (declared,))]
    assert len(parses) == 5  # each twin once
    # Four installs are held. The least recent one is read again; then one install more than the bound has room for.
    assert {peer.name for peer in discover_skill_peers(drive, repo_path=str(checkout))} == {"alpha", "beta"}
    others = []
    for index in range(peer_inventory.HELD_INSTALLS - 3):
        other = tmp_path / f"other_{index}"
        (other / "skills" / "gamma").mkdir(parents=True)
        (other / "skills" / "gamma" / "SKILL.md").write_text(_manifest("gamma"), encoding="utf-8")
        discover_skill_peers(other, repo_path="")
        others.append(other)
    assert len(peer_inventory._HELD_FACTS) == peer_inventory.HELD_INSTALLS  # a memory bound over installs
    assert (str(drive), "") not in peer_inventory._HELD_FACTS and len(_held(others[-1])) == 1
    parses.clear()
    assert {peer.name for peer in discover_skill_peers(drive, repo_path=str(checkout))} == {"alpha", "beta"}
    assert parses == []  # the install read again just before the overflow stayed
    assert [(peer.name, peer.conflicts) for peer in discover_skill_peers(drive, repo_path="")] == [("alpha", ())]
    assert len(parses) == 1  # the least recently read one was released and is parsed again: meaning is unchanged
