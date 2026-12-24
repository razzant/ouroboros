"""The model's own file tools and the runtime secret-target check name peer state as Files does.

Peer link and Windows hosting state (with its list of trusted passkeys) is what ``peer_link_store.is_secret_file``
names. Below Cyber Pro the file tools on ``runtime_data`` never read, list, search, write or append to it, under any
spelling (a link into it, a hard link of the hosting state or the passkey list, another case), while ordinary state stays listed, readable and writable; Cyber Pro keeps the exemption the
skill owner-state and ``settings.json`` guards have. The runtime secret-target check names it in every mode. Files'
own exclusion is ``tests/test_peer_state_files.py``.
"""
from __future__ import annotations

import json

import pytest

from ouroboros.tools import core_secret_paths
from tests.test_file_resource_consistency import environment as environment

LINK = "0123456789abcdef"
HELD = "fictional-peer-state"
# The door key, a link's sending key, the links registry, the hosting state, its trusted passkeys and a file of the
# elevated step's stage.
PEER_STATE = ("state/peer_tls/door.pem", f"state/peer_links/{LINK}/token.json", "state/peer_links.json",
              "state/win_hosting.json", "state/win_hosting_passkeys.json", "state/win_hosting_stage/op-1/result.json")
# Beside them directly in ``state``: a copy of the hosting state set aside as unreadable, a channel descriptor and the
# passkey list's landing file and lock.
SIBLINGS = ("state/win_hosting.json.unreadable-17", f"state/c-{LINK}.json",
            "state/.win_hosting_passkeys.json.tmp.1.2.abcd1234", "state/win_hosting_passkeys.json.lock")


def _hold(data) -> dict:
    """Peer state beside ordinary state (``state/other.json``), every file holding ``HELD``; their bytes by path."""
    for rel in (*PEER_STATE, *SIBLINGS, "state/other.json"):
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_text(json.dumps({"held": HELD}), encoding="utf-8")
    return {path: path.read_bytes() for path in (data / "state").rglob("*") if path.is_file()}


def _peer_rows(rows) -> list:
    return [row for row in rows if row.startswith(("state/peer", "state/win_hosting", "state/.win_hosting",
                                                    "state/c-"))]


@pytest.mark.parametrize("rel", PEER_STATE)
def test_file_tools_neither_read_nor_write_peer_state(environment, rel):
    reg, _ctx, _home, _work, data = environment
    held = _hold(data)
    read = reg.execute("read_file", {"root": "runtime_data", "path": rel})
    assert "DATA_READ_BLOCKED" in read and HELD not in read, read
    for mode in ("overwrite", "append"):
        wrote = reg.execute("write_file", {"root": "runtime_data", "path": rel, "content": "{}", "mode": mode,
                                           "force": True})
        assert "DATA_WRITE_BLOCKED" in wrote, (mode, wrote)
    assert {path: path.read_bytes() for path in held} == held


def test_listings_and_search_omit_peer_state_and_keep_ordinary_state(environment):
    reg, _ctx, _home, _work, data = environment
    _hold(data)
    listed = json.loads(reg.execute("list_files", {"root": "runtime_data", "path": "state"}))
    tree = json.loads(reg.execute("list_files", {"root": "runtime_data", "path": "state", "depth": 4}))
    assert "state/other.json" in listed and not _peer_rows(listed), listed
    assert "state/other.json" in tree["entries"] and not _peer_rows(tree["entries"]), tree
    assert "DATA_READ_BLOCKED" in reg.execute("list_files", {"root": "runtime_data", "path": "state/peer_links"})
    found = reg.execute("search_code", {"root": "runtime_data", "path": "state", "query": HELD})
    assert "runtime_data:state/other.json:1:" in found and not any(f"{rel}:" in found for rel in PEER_STATE), found
    assert HELD in reg.execute("read_file", {"root": "runtime_data", "path": "state/other.json"})
    wrote = reg.execute("write_file", {"root": "runtime_data", "path": "state/other.json", "content": "\n",
                                       "mode": "append"})
    assert wrote.startswith("OK: appended to runtime_data:"), wrote


def test_every_spelling_of_peer_state_is_refused(environment):
    """A hard link of the hosting state or the passkey list, another case and a link into a peer state folder are
    judged as given and resolved."""
    reg, _ctx, _home, _work, data = environment
    held = _hold(data)
    (data / "notes").mkdir()
    (data / "notes" / "hosting-copy.json").hardlink_to(data / "state" / "win_hosting.json")
    (data / "notes" / "passkeys-copy.json").hardlink_to(data / "state" / "win_hosting_passkeys.json")
    spellings = ["notes/hosting-copy.json", "notes/passkeys-copy.json", "state/Win_Hosting_Passkeys.JSON"]
    try:
        (data / "notes" / "to-tls").symlink_to(data / "state" / "peer_tls", target_is_directory=True)
        spellings.append("notes/to-tls/door.pem")
    except (OSError, NotImplementedError):
        pass  # this host may not make links; the hard link still names the hosting state
    for rel in spellings:
        read = reg.execute("read_file", {"root": "runtime_data", "path": rel})
        assert "DATA_READ_BLOCKED" in read and HELD not in read, (rel, read)
        appended = reg.execute("write_file", {"root": "runtime_data", "path": rel, "content": "{}", "mode": "append"})
        assert "DATA_WRITE_BLOCKED" in appended, (rel, appended)
    assert json.loads(reg.execute("list_files", {"root": "runtime_data", "path": "notes"})) == []
    assert {path: path.read_bytes() for path in held} == held


def test_cyber_pro_keeps_the_owner_state_exemption(environment, monkeypatch):
    """The surviving path: Cyber Pro reads, lists and writes peer state as it does skill owner state."""
    from ouroboros.config import get_runtime_mode

    reg, _ctx, _home, _work, data = environment
    _hold(data)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    assert get_runtime_mode() == "cyber_pro"
    assert HELD in reg.execute("read_file", {"root": "runtime_data", "path": "state/peer_tls/door.pem"})
    assert "state/peer_links.json" in json.loads(reg.execute("list_files", {"root": "runtime_data", "path": "state"}))
    wrote = reg.execute("write_file", {"root": "runtime_data", "path": "state/win_hosting_stage/op-1/result.json",
                                       "content": "\n", "mode": "append"})
    assert wrote.startswith("OK: appended to runtime_data:"), wrote


def test_the_runtime_secret_target_check_names_peer_state(environment):
    _reg, ctx, _home, _work, data = environment
    _hold(data)
    check = core_secret_paths.make_runtime_secret_target_check(ctx.repo_dir, ctx=ctx)
    for rel in (*PEER_STATE, *SIBLINGS):
        assert check(data / rel), rel
        assert core_secret_paths.is_runtime_secret_target(data / rel, ctx.repo_dir, data_root=data, ctx=ctx,
                                                          include_owner_state=False), rel
    assert not check(data / "state" / "other.json")


@pytest.mark.parametrize("edits", [False, True], ids=["edit_text", "edit_text-edits"])
def test_editors_never_change_peer_state(environment, edits):
    reg, _ctx, _home, _work, data = environment
    held = _hold(data)
    change = {"edits": [{"old_str": HELD, "new_str": "edited"}]} if edits else {"old_str": HELD, "new_str": "edited"}
    for rel in PEER_STATE:
        edited = reg.execute("edit_text", {"root": "runtime_data", "path": rel, "force": True, **change})
        assert "EDIT_TEXT_BLOCKED" in edited, (rel, edited)
    assert {path: path.read_bytes() for path in held} == held


def test_batch_and_patch_editors_never_change_peer_state(environment):
    """edit_batch and apply_patch (update, add, delete) refuse peer state while keeping ordinary state editable."""
    reg, _ctx, _home, _work, data = environment
    held = _hold(data)
    line = json.dumps({"held": HELD})
    for rel in PEER_STATE:
        batch = reg.execute("edit_batch", {
            "root": "runtime_data", "force": True,
            "edits": [
                {"path": "state/other.json", "old_str": HELD, "new_str": "other-edited"},
                {"path": rel, "old_str": HELD, "new_str": "edited"},
            ],
        })
        assert "EDIT_BATCH_BLOCKED" in batch, (rel, batch)
        updated = reg.execute("apply_patch", {
            "root": "runtime_data", "force": True,
            "patch": f"*** Update File: {rel}\n-{line}\n+{{\"held\": \"edited\"}}\n",
        })
        assert "APPLY_PATCH_BLOCKED" in updated, (rel, updated)
        deleted = reg.execute("apply_patch", {
            "root": "runtime_data", "force": True,
            "patch": f"*** Delete File: {rel}\n",
        })
        assert "APPLY_PATCH_BLOCKED" in deleted, (rel, deleted)
    for new_rel in ("state/peer_tls/extra.pem", "state/win_hosting_stage/op-2/result.json", f"state/c-{LINK}2.json"):
        added = reg.execute("apply_patch", {
            "root": "runtime_data", "force": True,
            "patch": f"*** Add File: {new_rel}\n+extra\n",
        })
        assert "APPLY_PATCH_BLOCKED" in added and not (data / new_rel).exists(), (new_rel, added)
    assert {path: path.read_bytes() for path in held} == held
    # Ordinary state stays editable through all three editors.
    ok_text = reg.execute("edit_text", {"root": "runtime_data", "path": "state/other.json", "force": True,
                                        "old_str": HELD, "new_str": "step-1"})
    assert ok_text.startswith("✅ Replaced in"), ok_text
    ok_batch = reg.execute("edit_batch", {"root": "runtime_data", "edits": [
        {"path": "state/other.json", "old_str": "step-1", "new_str": "step-2"}]})
    assert ok_batch.startswith("✅"), ok_batch
    ok_patch = reg.execute("apply_patch", {
        "root": "runtime_data",
        "patch": "*** Update File: state/other.json\n-{\"held\": \"step-2\"}\n+{\"held\": \"step-3\"}\n",
    })
    assert ok_patch.startswith("✅"), ok_patch
    assert json.loads((data / "state/other.json").read_text(encoding="utf-8")) == {"held": "step-3"}


def test_editors_refuse_every_spelling_of_peer_state(environment):
    """Hard links, symlinks into peer state, and lexical peer-state paths are refused by every editor."""
    reg, _ctx, _home, _work, data = environment
    held = _hold(data)
    line = json.dumps({"held": HELD})
    (data / "notes").mkdir()
    (data / "notes" / "hosting-copy.json").hardlink_to(data / "state" / "win_hosting.json")
    (data / "notes" / "passkeys-copy.json").hardlink_to(data / "state" / "win_hosting_passkeys.json")
    spellings = ["notes/hosting-copy.json", "notes/passkeys-copy.json", "state/WIN_HOSTING_PASSKEYS.json"]
    try:
        (data / "notes" / "to-tls").symlink_to(data / "state" / "peer_tls", target_is_directory=True)
        spellings.append("notes/to-tls/door.pem")
        # Lexical peer-state folder pointing at ordinary data: resolved target is outside peer_tls, lexical is inside.
        (data / "notes" / "ordinary.txt").write_text(line, encoding="utf-8")
        (data / "state" / "peer").symlink_to(data / "notes", target_is_directory=True)
        spellings.append("state/peer/ordinary.txt")
    except (OSError, NotImplementedError):
        pass
    for rel in spellings:
        single = reg.execute("edit_text", {"root": "runtime_data", "path": rel, "force": True,
                                           "old_str": HELD, "new_str": "edited"})
        assert "EDIT_TEXT_BLOCKED" in single, (rel, single)
        multi = reg.execute("edit_text", {"root": "runtime_data", "path": rel, "force": True,
                                          "edits": [{"old_str": HELD, "new_str": "edited"}]})
        assert "EDIT_TEXT_BLOCKED" in multi, (rel, multi)
        batch = reg.execute("edit_batch", {"root": "runtime_data", "force": True,
                                           "edits": [{"path": rel, "old_str": HELD, "new_str": "edited"}]})
        assert "EDIT_BATCH_BLOCKED" in batch, (rel, batch)
        patched = reg.execute("apply_patch", {
            "root": "runtime_data", "force": True,
            "patch": f"*** Update File: {rel}\n-{line}\n+{{\"held\": \"edited\"}}\n",
        })
        assert "APPLY_PATCH_BLOCKED" in patched, (rel, patched)
        deleted = reg.execute("apply_patch", {
            "root": "runtime_data", "force": True,
            "patch": f"*** Delete File: {rel}\n",
        })
        assert "APPLY_PATCH_BLOCKED" in deleted, (rel, deleted)
    assert {path: path.read_bytes() for path in held} == held
    if (data / "notes" / "ordinary.txt").exists():
        assert (data / "notes" / "ordinary.txt").read_text(encoding="utf-8") == line


def test_cyber_pro_allows_editors_on_peer_state(environment, monkeypatch):
    """Cyber Pro keeps the same exemption for file editors as for read_file, write_file, and settings.json."""
    from ouroboros.config import get_runtime_mode

    reg, _ctx, _home, _work, data = environment
    _hold(data)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    assert get_runtime_mode() == "cyber_pro"
    target = "state/win_hosting_stage/op-1/result.json"
    ok_text = reg.execute("edit_text", {"root": "runtime_data", "path": target, "old_str": HELD, "new_str": "cyber-1"})
    assert ok_text.startswith("✅ Replaced in"), ok_text
    ok_edits = reg.execute("edit_text", {"root": "runtime_data", "path": target,
                                         "edits": [{"old_str": "cyber-1", "new_str": "cyber-2"}]})
    assert ok_edits.startswith("✅"), ok_edits
    ok_batch = reg.execute("edit_batch", {"root": "runtime_data", "edits": [
        {"path": target, "old_str": "cyber-2", "new_str": "cyber-3"}]})
    assert ok_batch.startswith("✅"), ok_batch
    ok_patch = reg.execute("apply_patch", {
        "root": "runtime_data",
        "patch": f"*** Update File: {target}\n-{{\"held\": \"cyber-3\"}}\n+{{\"held\": \"cyber-4\"}}\n",
    })
    assert ok_patch.startswith("✅"), ok_patch
    assert json.loads((data / target).read_text(encoding="utf-8")) == {"held": "cyber-4"}
