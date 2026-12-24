"""F4: full and projected peers agree on identity, state and conflict verdicts.

The projection writes nothing and reads payloads only for required deployment
packages at their pinned paths. The conflict owner also bounds the ordered
verdict and excludes peers whose activation has not settled.
"""
from __future__ import annotations

import builtins
import json
import os
import pathlib
import stat
from collections import Counter, OrderedDict
from contextlib import ExitStack, contextmanager

import pytest

from ouroboros import (
    deployment_extensions,
    deployment_policy,
    skill_conflicts,
    skill_discovery_reuse,
    skill_identity,
    skill_loader,
    skill_peer_inventory,
)
from ouroboros.skill_install_record import activation_journal_path
from ouroboros.skill_loader import (
    discover_skills,
    save_enabled,
    skill_conflict_status,
)
from ouroboros.skill_peer_inventory import SkillPeer, discover_conflict_peers, discover_skill_peers

BUCKETS = ("native", "clawhub", "external", "ouroboroshub")


def _manifest(name: str, *, conflicts=(), extra: str = "") -> str:
    conflict_text = "[" + ", ".join(json.dumps(item) for item in conflicts) + "]"
    return (
        "---\n"
        f"name: {name}\n"
        "description: differential fixture\n"
        "version: 1.0.0\n"
        "type: instruction\n"
        f"conflicts: {conflict_text}\n"
        f"{extra}"
        "---\n"
        "body\n"
    )


def _write(skill_dir: pathlib.Path, text: str | None, *, payload: bytes | None = b"payload") -> None:
    skill_dir.mkdir(parents=True, exist_ok=True)
    if text is not None:
        (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
    if payload is not None:
        (skill_dir / "data.bin").write_bytes(payload)


def _tree(root: pathlib.Path) -> dict:
    """Each entry below ``root`` by relative name: a link with its target, a directory, or a file with its bytes."""
    out = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            out[rel] = ("link", os.readlink(path))
        elif path.is_dir():
            out[rel] = ("dir",)
        else:
            out[rel] = ("file", path.read_bytes())
    return out


def _rows(items) -> Counter:
    rows = Counter()
    for item in items:
        assert item.enabled is True or item.enabled is False, item
        assert item.identity_collision is True or item.identity_collision is False, item
        assert isinstance(item.conflicts, tuple), item
        rows[item.name, item.location, item.skill_dir, item.enabled, item.conflicts, item.identity_collision] += 1
    return rows


@pytest.fixture()
def differential_root(tmp_path):
    """One root holding every peer shape the projection has to reproduce."""
    drive = tmp_path / "drive"
    skills = drive / "skills"
    checkout = tmp_path / "checkout"

    # One ordinary skill per bucket, with a one-sided conflict declaration
    # pointing at the NEXT bucket's skill.
    for index, bucket in enumerate(BUCKETS):
        target = BUCKETS[(index + 1) % len(BUCKETS)]
        _write(skills / bucket / f"in_{bucket}",
               _manifest(f"display-{bucket}", conflicts=(f"in_{target}",)))
        save_enabled(drive, f"in_{bucket}", index % 2 == 0)

    _write(skills / "loose_pkg", _manifest("display-loose"))
    save_enabled(drive, "loose_pkg", True)
    _write(checkout / "repo_pkg", _manifest("display-repo", conflicts=("loose_pkg",)))
    save_enabled(drive, "repo_pkg", True)

    _write(skills / "external" / "malformed_pkg", "---\nname: [\n---\n")
    save_enabled(drive, "malformed_pkg", True)
    _write(skills / "external" / "unreadable_manifest", _manifest("x"))
    _write(skills / "external" / "missing_manifest", None, payload=b"orphan")
    save_enabled(drive, "missing_manifest", True)

    # An unreadable payload leaves its valid declaration and switch intact.
    _write(skills / "external" / "unreadable_payload",
           _manifest("display-unreadable", conflicts=("loose_pkg",)))
    save_enabled(drive, "unreadable_payload", True)

    # A launcher seed for another platform: discovery hides it, so it is no peer.
    _write(skills / "native" / "elsewhere_seed",
           _manifest("elsewhere", conflicts=("in_clawhub",), extra="os: [plan9]\n"))
    (skills / "native" / "elsewhere_seed" / ".seed-origin").write_text("seeded_from=skills\n", encoding="utf-8")
    save_enabled(drive, "elsewhere_seed", True)

    # Identity collision: the same sanitised basename in two canonical roots.
    _write(skills / "clawhub" / "twin_pkg", _manifest("twin-one", conflicts=("loose_pkg",)))
    _write(checkout / "twin_pkg", _manifest("twin-two"))
    save_enabled(drive, "twin_pkg", True)

    return {"drive": drive, "checkout": checkout, "skills": skills}


def _differential_rows(root: dict) -> Counter:
    """What ``differential_root`` holds, written down from its construction rather than taken from either loader."""
    skills, checkout = root["skills"].resolve(), root["checkout"].resolve()
    external = skills / "external"
    return Counter([
        ("in_native", "native", skills / "native" / "in_native", True, ("in_clawhub",), False),
        ("in_clawhub", "clawhub", skills / "clawhub" / "in_clawhub", False, ("in_external",), False),
        ("in_external", "external", external / "in_external", True, ("in_ouroboroshub",), False),
        ("in_ouroboroshub", "ouroboroshub", skills / "ouroboroshub" / "in_ouroboroshub", False, ("in_native",), False),
        ("loose_pkg", "external", skills / "loose_pkg", True, (), False),
        ("repo_pkg", "user_repo", checkout / "repo_pkg", True, ("loose_pkg",), False),
        ("malformed_pkg", "external", external / "malformed_pkg", False, (), False),
        ("unreadable_manifest", "external", external / "unreadable_manifest", False, (), False),
        ("unreadable_payload", "external", external / "unreadable_payload", True, ("loose_pkg",), False),
        ("twin_pkg", "clawhub", skills / "clawhub" / "twin_pkg", False, (), True),
        ("twin_pkg", "user_repo", checkout / "twin_pkg", False, (), True),
    ])


def _flat_pair(drive: pathlib.Path) -> pathlib.Path:
    """The #1195 flat root: both switches On, display names distinct from their folders."""
    first = drive / "skills" / "alpha"
    _write(first, _manifest("display-alpha", conflicts=("beta",)), payload=None)
    (first / "payload.bin").write_bytes(b"large payload")
    _write(drive / "skills" / "beta", _manifest("display-beta"), payload=None)
    save_enabled(drive, "alpha", True)
    save_enabled(drive, "beta", True)
    return drive


def _make_unreadable(paths: list[pathlib.Path]) -> set:
    """Return the actual POSIX read refusals; privileged and Windows reads may succeed."""
    for path in paths:
        path.read_bytes()
        if os.name != "nt":
            path.chmod(0)
    refused = set()
    for path in paths:
        try:
            path.read_bytes()
        except PermissionError:
            refused.add(path)
    return refused


@contextmanager
def _restricted_reads(paths):
    # Register every restore before any chmod; a failed restore must not skip the others.
    with ExitStack() as restore:
        if os.name != "nt":
            for path in paths:
                restore.callback(path.chmod, stat.S_IMODE(path.stat().st_mode))
        yield _make_unreadable(paths)


def test_peer_projection_matches_full_discovery_over_every_shape(differential_root):
    drive = differential_root["drive"]
    checkout = str(differential_root["checkout"])
    skills = differential_root["skills"]
    restricted = [
        skills / "external" / "unreadable_manifest" / "SKILL.md",
        skills / "external" / "unreadable_payload" / "data.bin",
    ]
    with _restricted_reads(restricted) as refused:
        manifest_refused, payload_refused = (path in refused for path in restricted)
        full = discover_skills(drive, repo_path=checkout)
        peers = list(discover_skill_peers(drive, repo_path=checkout))
        assert _rows(peers) == _rows(full) == _differential_rows(differential_root)
        assert {peer.name for peer in peers if peer.manifest_error} == {"malformed_pkg"} | (
            {"unreadable_manifest"} if manifest_refused else set())
        loaded = {skill.name: skill for skill in full}
        for name, prefix, was_refused in (("unreadable_manifest", "manifest unreadable", manifest_refused),
                                           ("unreadable_payload", "payload unreadable", payload_refused)):
            error = loaded[name].load_error
            assert (error.startswith(prefix) if was_refused else error == ""), name
        assert (loaded["unreadable_payload"].content_hash == "") is payload_refused
        assert {peer.name for peer in peers if peer.identity_collision} == {"twin_pkg"}
        assert "missing_manifest" not in {peer.name for peer in peers}
        assert "elsewhere_seed" not in {peer.name for peer in peers}

        for subject in full:
            assert skill_conflict_status(subject, peers) == skill_conflict_status(subject, full), subject.name


def test_conflict_projection_reaches_the_full_verdict_without_off_manifests(differential_root, monkeypatch):
    drive = differential_root["drive"]
    checkout = str(differential_root["checkout"])
    skills = differential_root["skills"].resolve()
    external = skills / "external"
    switchable = external / "unreadable_manifest"
    undecodable = external / "undecodable_manifest"
    manifest = switchable / "SKILL.md"
    restricted = [manifest, external / "unreadable_payload" / "data.bin"]
    _write(undecodable, None)
    (undecodable / "SKILL.md").write_bytes(b"---\nname: \xff\n---\n")
    save_enabled(drive, "undecodable_manifest", True)
    switch = drive / "state" / "skills" / switchable.name / "enabled.json"
    expected = _differential_rows(differential_root)
    expected[(undecodable.name, "external", undecodable, False, (), False)] = 1
    switch_identity = (switchable.name, "external", switchable)
    # Also attempt On manifests whose errors or platform rule exclude them from the narrow result.
    always_open = [row[2] for row in expected if row[3]] + [
        external / "malformed_pkg", skills / "native" / "elsewhere_seed", undecodable]
    opened, failed, real = [], {}, skill_peer_inventory._manifest_text_for_dir

    def reading(path):
        opened.append(path)
        try:
            return real(path)
        except skill_loader._ManifestUnreadable as exc:
            failed[path.name] = type(exc.err).__name__
            raise

    # The platform-hidden seed has a switch but no row in the result.
    unique = {row[0] for row in expected if not row[5]} | {"elsewhere_seed"}
    switch_reads, real_state = [], skill_loader.read_json_dict

    def reading_state(path):
        if path.name == "enabled.json":
            name = path.parent.name
            switch_reads.append((name, any(directory.name == name for directory in opened)))
        return real_state(path)

    monkeypatch.setattr(skill_peer_inventory, "_manifest_text_for_dir", reading)
    monkeypatch.setattr(skill_loader, "read_json_dict", reading_state)
    with _restricted_reads(restricted) as refused:
        for switched_on in (False, True):
            if switched_on:
                save_enabled(drive, switchable.name, True)
                if manifest not in refused:
                    del expected[(*switch_identity, False, (), False)]
                    expected[(*switch_identity, True, (), False)] = 1
            paths = [*always_open, switchable] if switched_on else always_open
            errors = {undecodable.name: "UnicodeDecodeError"}
            if switched_on and manifest in refused:
                errors[switchable.name] = "PermissionError"

            opened.clear()
            full = discover_skills(drive, repo_path=checkout)
            everything = list(discover_skill_peers(drive, repo_path=checkout))
            assert _rows(full) == _rows(everything) == expected, switched_on
            assert {"in_clawhub", "in_ouroboroshub", switchable.name} <= {path.name for path in opened}
            assert switch.exists() is switched_on
            for subject in full:
                opened.clear()
                failed.clear()
                switch_reads.clear()
                projected = list(discover_conflict_peers(drive, subject.name, repo_path=checkout))
                case = (switched_on, subject.name)
                assert skill_conflict_status(subject, projected) == skill_conflict_status(subject, full), case
                assert skill_conflict_status(subject, projected) == skill_conflict_status(subject, everything), case
                assert Counter(opened) == Counter(path for path in paths if path.name != subject.name), case
                assert failed == {name: error for name, error in errors.items() if name != subject.name}, case
                assert all(not peer.manifest_error for peer in projected), case
                assert _rows(projected) == Counter({row: n for row, n in expected.items()
                                                   if row[3] and row[0] != subject.name}), case
                # Once per eligible switch, before its own manifest; order between packages is free.
                assert Counter(switch_reads) == Counter((name, False) for name in unique if name != subject.name), case
            assert switch.exists() is switched_on


def test_peer_projection_writes_nothing_into_the_root_it_reads(differential_root):
    """A passive peer scan is a pure read: no state dirs, no enabled.json stubs, no rewritten byte.

    Names, types and bytes of both roots are compared around each pass, the wide and the narrow one, and a
    package whose switch was never saved still has no state. Compared end states cannot show a write that the
    pass itself undid before returning."""
    drive, checkout = differential_root["drive"], differential_root["checkout"]
    ordinary = SkillPeer(name="loose_pkg", location="external",
                         skill_dir=(differential_root["skills"] / "loose_pkg").resolve(), enabled=True)
    never_saved = drive / "state" / "skills" / "unreadable_manifest"
    for observe in (lambda: discover_skill_peers(drive, repo_path=str(checkout)),
                    lambda: discover_conflict_peers(drive, "repo_pkg", repo_path=str(checkout))):
        before = (_tree(drive), _tree(checkout))
        assert not never_saved.exists()
        assert ordinary in observe()
        assert (_tree(drive), _tree(checkout)) == before
        assert not never_saved.exists()


def test_peer_projection_reads_payloads_only_at_a_required_pinned_path(differential_root, tmp_path, monkeypatch):
    drive, checkout = differential_root["drive"], str(differential_root["checkout"])
    flat = _flat_pair(tmp_path / "flat")
    loose, alpha = (differential_root["skills"] / "loose_pkg").resolve(), (flat / "skills" / "alpha").resolve()
    flat_payload = alpha / "payload.bin"
    payloads = {str(flat_payload)} | {str(path.resolve()) for path in tmp_path.rglob("data.bin")}
    calls = {"n": 0}
    real = skill_loader.compute_content_hash

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(skill_loader, "compute_content_hash", counted)
    digested, opened = [], []
    real_digest, real_open, real_builtin_open = skill_identity._file_sha256, pathlib.Path.open, builtins.open
    monkeypatch.setattr(skill_identity, "_file_sha256",
                        lambda path, rel: digested.append(path) or real_digest(path, rel))
    monkeypatch.setattr(pathlib.Path, "open",
                        lambda self, *args, **kwargs: opened.append(str(self)) or real_open(self, *args, **kwargs))
    monkeypatch.setattr(builtins, "open", lambda file, *args, **kwargs: opened.append(str(file))
                        or real_builtin_open(file, *args, **kwargs))
    ordinary = SkillPeer(name="loose_pkg", location="external", skill_dir=loose, enabled=True)
    assert ordinary in discover_skill_peers(drive, repo_path=checkout)
    assert ordinary in discover_conflict_peers(drive, "repo_pkg", repo_path=checkout)
    flat_wide = discover_skill_peers(flat, repo_path="")
    alpha_row = ("alpha", "external", alpha, True, ("beta",), False)
    expected_flat = Counter([alpha_row, ("beta", "external", alpha.with_name("beta"), True, (), False)])
    assert _rows(flat_wide) == expected_flat
    assert _rows(discover_conflict_peers(flat, "beta", repo_path="")) == Counter([alpha_row])
    assert calls["n"] == 0, "the cheap peer scan hashed a payload"
    assert digested == [] and not payloads & set(opened), "the cheap peer scan read a payload"
    discover_skills(drive, repo_path=checkout)
    assert _rows(discover_skills(flat, repo_path="")) == expected_flat
    assert calls["n"] > 0
    for payload in (loose / "data.bin", flat_payload):
        assert payload in digested and str(payload) in opened, payload

    # A matching deployment pin enables the required package over its saved Off.
    pair = tmp_path / "pair"
    _write(pair / "skills" / "external" / "subject", _manifest("subject"))
    _write(pair / "skills" / "external" / "required", "---\nname: required\ndescription: required neighbour\n"
           "version: 1.0.0\ntype: extension\nentry: plugin.py\nconflicts: [subject]\n---\n")
    subject_dir, required_dir = ((pair / "skills" / "external" / name).resolve() for name in ("subject", "required"))
    (required_dir / "plugin.py").write_text("raise SystemExit('discovery never runs this')\n", encoding="utf-8")
    save_enabled(pair, "subject", True)
    save_enabled(pair, "required", False)
    assert skill_loader.load_enabled(pair, "required") is False
    digest = skill_loader.load_skill(required_dir, pair).content_hash
    switch = pair / "state" / "skills" / "required" / "enabled.json"
    kept = {path: path.read_bytes() for path in [switch, *subject_dir.iterdir(), *required_dir.iterdir()]}
    monkeypatch.delenv(deployment_policy.POLICY_ENV, raising=False)
    monkeypatch.delenv(deployment_policy.GENERATION_ENV, raising=False)

    def started_cold(observe, read: bool):
        # A held load can carry an effective switch from the previous policy.
        monkeypatch.setattr(deployment_policy, "_STATE", None)
        monkeypatch.setattr(skill_discovery_reuse, "_SKILLS", OrderedDict())
        for owner in (skill_discovery_reuse, skill_identity):
            monkeypatch.setattr(owner, "_DIGESTS", OrderedDict())
        digested.clear()
        opened.clear()
        calls["n"] = 0
        peers = observe()
        assert calls["n"] == int(read) and {path.parent for path in digested} == ({required_dir} if read else set())
        required_payloads = {required_dir / "data.bin", required_dir / "plugin.py"}
        payloads = required_payloads | {subject_dir / "data.bin"}
        expected_payloads = required_payloads if read else set()
        assert payloads & set(digested) == expected_payloads
        assert {path for path in payloads if str(path) in opened} == expected_payloads
        return peers

    wrong = ("0" if digest[0] != "0" else "1") + digest[1:]
    for label, pinned, pin, saved, at_path, read, on in (
            ("unmanaged", None, "", False, False, False, False),
            ("exact", required_dir, digest, False, True, True, True),
            ("digest", required_dir, wrong, False, True, True, False),
            ("path", tmp_path / "elsewhere" / "required", digest, False, False, False, False),
            # A saved On already settles enablement, even at the pinned path.
            ("saved_on", required_dir, digest, True, True, False, True)):
        if saved:  # Last row. Only the switch changes; retain the original package bytes.
            save_enabled(pair, "required", True)
            assert skill_loader.load_enabled(pair, "required") is True, label
            kept[switch] = switch.read_bytes()
        if pinned is not None:
            policy = tmp_path / f"{label}-policy.json"
            policy.write_text(json.dumps({"version": 1, "extensions": {"when_unmet": "warn", "required": [
                {"name": "required", "path": str(pinned), "content_hash": pin}]}}), encoding="utf-8")
            monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
        wide = started_cold(lambda: discover_skill_peers(pair, repo_path=""), read)
        narrow = started_cold(lambda: discover_conflict_peers(pair, "subject", repo_path=""), read)
        full = discover_skills(pair, repo_path="")
        rows = {"subject": ("subject", "external", subject_dir, True, (), False),
                "required": ("required", "external", required_dir, on, ("subject",), False)}
        assert _rows(wide) == _rows(full) == Counter(rows.values()), label
        assert _rows(narrow) == Counter([rows["required"]] if on else []), label
        (subject,) = [skill for skill in full if skill.name == "subject"]
        blocked = {"code": "skill_conflict", "skills": ["required"], "omitted": 0} if on else None
        assert [skill_conflict_status(subject, list(items)) for items in (wide, narrow, full)] == [blocked] * 3, label
        assert {path: path.read_bytes() for path in kept} == kept, label
        # A saved Off admits a read even for a wrong digest at this path. Ask last to keep both observations cold.
        assert deployment_extensions.at_required_path("required", required_dir) is at_path, label


def test_one_sided_conflicts_are_binding_only_while_the_other_peer_is_enabled(tmp_path):
    drive = tmp_path / "drive"
    skills = drive / "skills" / "external"
    _write(skills / "declares", _manifest("declares", conflicts=("target",)))
    _write(skills / "target", _manifest("target"))
    save_enabled(drive, "declares", True)
    save_enabled(drive, "target", True)

    def verdicts():
        """One observation: who is there, switched how, and each subject's verdict over the light and the full list."""
        full = discover_skills(drive, repo_path="")
        peers = list(discover_skill_peers(drive, repo_path=""))
        present = sorted((item.name, item.enabled) for item in full)
        assert sorted((peer.name, peer.enabled) for peer in peers) == present
        return present, {subject.name: (skill_conflict_status(subject, peers), skill_conflict_status(subject, full))
                         for subject in full}

    def blocked(name):
        return {"code": "skill_conflict", "skills": [name], "omitted": 0}

    present, verdict = verdicts()
    assert present == [("declares", True), ("target", True)]
    # symmetric enforcement while both are enabled, the same over either peer list
    assert verdict == {"declares": (blocked("target"),) * 2, "target": (blocked("declares"),) * 2}

    save_enabled(drive, "target", False)
    for _ in range(2):  # observed again, the answer holds
        present, verdict = verdicts()
        assert present == [("declares", True), ("target", False)]
        # A DISABLED peer is inert: the enabled declarer no longer conflicts.  The
        # disabled subject still sees the enabled declarer, which is the existing
        # asymmetry the projection must reproduce rather than "improve".
        assert verdict == {"declares": (None, None), "target": (blocked("declares"),) * 2}


def test_collision_placeholders_never_carry_enablement_or_conflicts(tmp_path):
    drive = tmp_path / "drive"
    checkout = tmp_path / "checkout"
    external = drive / "skills" / "external"
    _write(external / "dup", _manifest("dup-a", conflicts=("other",)))
    _write(checkout / "dup", _manifest("dup-b", conflicts=("other",)))
    _write(external / "other", _manifest("other"))
    save_enabled(drive, "dup", True)
    save_enabled(drive, "other", True)
    expected = Counter([("dup", "external", (external / "dup").resolve(), False, (), True),
                        ("dup", "user_repo", (checkout / "dup").resolve(), False, (), True),
                        ("other", "external", (external / "other").resolve(), True, (), False)])

    def verdict():
        peers = list(discover_skill_peers(drive, repo_path=str(checkout)))
        full = discover_skills(drive, repo_path=str(checkout))
        assert _rows(peers) == _rows(full) == expected
        (other,) = [item for item in full if item.name == "other"]
        return skill_conflict_status(other, peers), skill_conflict_status(other, full)

    assert verdict() == (None, None)
    _write(external / "rival", _manifest("rival", conflicts=("other",)))
    save_enabled(drive, "rival", True)
    expected[("rival", "external", (external / "rival").resolve(), True, ("other",), False)] = 1
    assert verdict() == ({"code": "skill_conflict", "skills": ["rival"], "omitted": 0},) * 2

    # #1195: flat + checkout collision without saved switches, beside malformed YAML.
    flat_drive, flat_checkout = tmp_path / "flat" / "drive", tmp_path / "flat" / "checkout"
    _write(flat_drive / "skills" / "same", _manifest("one"), payload=None)
    _write(flat_checkout / "same", _manifest("two"), payload=None)
    _write(flat_drive / "skills" / "broken", "---\nname: [\n---\n", payload=None)
    peers = list(discover_skill_peers(flat_drive, repo_path=str(flat_checkout)))
    expected_flat = Counter([("same", "external", (flat_drive / "skills" / "same").resolve(), False, (), True),
                             ("same", "user_repo", (flat_checkout / "same").resolve(), False, (), True),
                             ("broken", "external", (flat_drive / "skills" / "broken").resolve(), False, (), False)])
    assert _rows(peers) == _rows(discover_skills(flat_drive, repo_path=str(flat_checkout))) == expected_flat
    assert [peer.manifest_error for peer in peers if not peer.identity_collision] == ["SkillManifestError"]


def test_skill_peer_is_immutable_and_non_executable(tmp_path):
    drive = tmp_path / "drive"
    skills = drive / "skills" / "external"
    _write(skills / "declares", _manifest("declares", conflicts=("target",)))
    _write(skills / "target", _manifest("target"))
    save_enabled(drive, "declares", True)
    save_enabled(drive, "target", True)
    wide = {peer.name: peer for peer in discover_skill_peers(drive, repo_path="")}
    (narrow,) = discover_conflict_peers(drive, "target", repo_path="")
    for peer in (wide["declares"], narrow):
        assert (peer.name, peer.enabled, peer.conflicts) == ("declares", True, ("target",))
        with pytest.raises(AttributeError):
            peer.enabled = False  # type: ignore[misc]
        assert (peer.name, peer.enabled, peer.conflicts) == ("declares", True, ("target",))
        assert not hasattr(peer, "content_hash")
        assert not hasattr(peer, "review")
        assert not hasattr(peer, "manifest")
        assert skill_conflict_status(wide["target"], [peer]) == {
            "code": "skill_conflict", "skills": ["declares"], "omitted": 0}
    save_enabled(drive, "target", False)
    (off,) = [peer for peer in discover_skill_peers(drive, repo_path="") if peer.name == "target"]
    assert off.enabled is False
    with pytest.raises(AttributeError):
        off.enabled = True  # type: ignore[misc]
    assert off.enabled is False


def test_a_peer_is_a_valid_subject_of_the_conflict_projection(tmp_path):
    """A lightweight subject without a manifest reaches the same verdict."""
    drive = tmp_path / "drive"
    skills = drive / "skills" / "external"
    _write(skills / "declares", _manifest("declares", conflicts=("target",)))
    _write(skills / "target", _manifest("target"))
    save_enabled(drive, "declares", True)
    save_enabled(drive, "target", True)
    full = {s.name: s for s in discover_skills(drive, repo_path="")}
    peers = {p.name: p for p in discover_skill_peers(drive, repo_path="")}
    for name in ("declares", "target"):
        as_full = skill_conflict_status(full[name], list(peers.values()))
        as_peer = skill_conflict_status(peers[name], list(peers.values()))
        assert as_peer is not None, name
        assert as_full == as_peer, name


def test_the_conflict_owner_names_the_first_eight_peers_in_name_order_and_never_the_subject(tmp_path):
    drive = tmp_path / "drive"
    skills = drive / "skills" / "external"
    names = [f"peer_{index:02d}" for index in range(10)]
    declared = ["hub", *names[9::-2]]  # itself, then peer_09, peer_07, ... out of name order
    _write(skills / "hub", _manifest("hub", conflicts=declared))
    for name in names:
        _write(skills / name, _manifest(name, conflicts=() if name in declared else ("hub",)))
    for name in ("hub", *names):
        save_enabled(drive, name, True)
    full = discover_skills(drive, repo_path="")
    assert sorted(skill.name for skill in full) == ["hub", *names]
    (hub,) = [skill for skill in full if skill.name == "hub"]
    peers = list(discover_skill_peers(drive, repo_path=""))[::-1]  # handed over out of name order
    assert _rows(full) == _rows(peers)
    assert hub.enabled is True and "hub" in hub.conflicts
    assert skill_conflicts.enabled_skill_conflicts(hub, peers) == names
    assert skill_conflicts.skill_conflict_status(hub, peers) == {
        "code": "skill_conflict", "skills": names[:8], "omitted": 2}

    journal = activation_journal_path(drive, names[0])
    journal.parent.mkdir(parents=True)
    journal.write_text("{}", encoding="utf-8")  # unresolved activation, as in the live admission test
    assert skill_conflict_status(hub, full, drive_root=drive) == {
        "code": "skill_conflict", "skills": names[1:9], "omitted": 1}
