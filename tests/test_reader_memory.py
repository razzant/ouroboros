"""Owner Memory library over synthetic canonical documents and a real Chronicle index."""

import pytest

from ouroboros import config, knowledge, reader_memory, redaction
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory import Memory


_MIND = {"kind": "mind", "task_id": "fixture", "focus": {"role": "root"}}


@pytest.fixture
def installation(tmp_path, monkeypatch):
    root, repo = tmp_path / "data", tmp_path / "running-checkout"
    root.mkdir()
    repo.mkdir()
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(redaction, "configured_secret_values", lambda: ())
    return root, repo


def _note(root, topic, text, scope="global"):
    address = knowledge.resolve_knowledge_address(root, topic, scope)
    address.path.parent.mkdir(parents=True, exist_ok=True)
    address.path.write_bytes(text.encode("utf-8"))
    return address.path


def _saved(result):
    assert result.ok, result
    return result.record


def _write_record(store, text, room="1"):
    return _saved(store.write_note(room_id=room, task_id="fixture", text=text, author=_MIND))


def _snapshot(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            if p.is_file() else None for p in root.rglob("*")}


def test_fresh_chronicle_and_absent_text_do_not_seed_memory(installation):
    root, repo = installation
    (repo / "BIBLE.md").write_bytes("# Constitution\r\n\r\nα.\r\n".encode())
    (root / "BIBLE.md").write_text("not the serving constitution", encoding="utf-8")
    before = _snapshot(root)
    rows = {row["id"]: row for row in reader_memory.list_items(root)["items"]}
    assert list(rows) == ["constitution", "identity", "world", "scratchpad", "chronicle"]
    assert rows["chronicle"]["group"] == "Chronicle"
    assert reader_memory.read_item(root, "constitution")["text"] == "# Constitution\r\n\r\nα.\r\n"
    assert reader_memory.read_item(root, "chronicle")["text"] == "No Chronicle records have been saved yet."
    with pytest.raises(FileNotFoundError, match="Identity is unavailable"):
        reader_memory.read_item(root, "identity")
    assert _snapshot(root) == before


def test_plain_sources_keep_all_unicode_and_line_endings(installation):
    root, _ = installation
    memory = Memory(root)
    memory.identity_path().parent.mkdir()
    plain = {"identity": memory.identity_path(), "world": memory.world_path(), "scratchpad": memory.scratchpad_path()}
    for key, path in plain.items():
        exact = f"# {key}\r\n\r\nОбычная память 🐍\r\n"
        path.write_bytes(exact.encode("utf-8"))
        assert reader_memory.read_item(root, key)["text"] == exact
    assert [row["title"] for row in reader_memory.list_items(root, query="WoRlD")["items"]] == ["World"]


def test_knowledge_people_types_legacy_folders_and_archives_are_reachable(installation):
    root, _ = installation
    exact = "---\r\ntype: person-note\r\ntitle: Человек Э\r\nsummary: A named impression\r\n---\r\n# Notes\r\n"
    _note(root, "portraits/э", exact)
    _note(root, "people/sub/legacy", "# Legacy Person\nNo type was recorded.\n")
    _note(root, "figures/map", "---\ntype: guide\narchive: {at: '2026-01-01', reason: replaced}\n---\n# Old Map\n")
    _note(root, "report-on-figures", "No title\n")
    _note(root, "unrelated", "# Not global\n", scope="project:excluded")
    root.joinpath("memory", "knowledge", "index-full.md").write_text("# Generated", encoding="utf-8")
    rows = {row["id"]: row for row in reader_memory.list_items(root)["items"]}
    assert rows["note:portraits/э"]["group"] == rows["note:people/sub/legacy"]["group"] == "People"
    assert rows["note:portraits/э"]["title"] == "Человек Э"
    assert rows["note:figures/map"]["group"] == "Knowledge"
    assert rows["note:figures/map"]["detail"] == "Archived"
    assert rows["note:report-on-figures"]["title"] == "Report on figures"
    assert "note:unrelated" not in rows and "note:index-full" not in rows
    assert reader_memory.read_item(root, "note:portraits/э")["text"] == exact
    assert "archived" in reader_memory.read_item(root, "note:figures/map")["notice"]
    assert [row["id"] for row in reader_memory.list_items(root, query="чЕлоВек э")["items"]] == ["note:portraits/э"]


def test_a_long_document_reads_past_ordinary_preview_ceiling(installation):
    root, _ = installation
    exact = "# Long note\n\n" + ("A long retained paragraph.\n\n" * 43_000) + "A verifiable last paragraph.\n"
    assert len(exact) > 1_048_576
    _note(root, "long", exact)
    assert reader_memory.read_item(root, "note:long") == {"title": "Long note", "text": exact}


def test_chronicle_read_interprets_corrections_without_publishing(installation, monkeypatch):
    root, _ = installation
    store = ChronicleStore(root)
    original = _saved(store.publish_page(room_id="1", author=_MIND, text="# A real page\n\nIts own words.",
                                        covers={"mode": "range", "rows": ["a"], "stream_span": [0, 0]}))
    _saved(store.correct(original["id"], "A signed correction.", _MIND))
    record = _write_record(store, "A second room's note.", "2")
    mark = _saved(store.mark({"kind": "chronicle", "id": record["id"]}, "Not a book document.", _MIND, room_id="2"))
    before = _snapshot(root)

    def no_publishing(*args, **kwargs):
        pytest.fail("a read tried to enter Chronicle publication")

    monkeypatch.setattr(ChronicleStore, "_publishing", no_publishing)
    rows = {row["id"]: row for row in reader_memory.list_items(root)["items"]}
    assert rows["record:" + original["id"]]["title"] == "A real page"
    assert rows["record:" + original["id"]]["group"] == "Chronicle"
    assert "record:" + record["id"] in rows
    assert "record:" + mark["id"] not in rows
    result = reader_memory.read_item(root, "record:" + original["id"])
    assert result["text"].startswith(original["text"] + "\n\n")
    assert result["text"].endswith("\nA signed correction.")
    with pytest.raises(FileNotFoundError):
        reader_memory.read_item(root, "record:" + mark["id"])
    assert _snapshot(root) == before


def test_current_chronicle_on_name_only_storage_uses_standard_locked_reads(installation, monkeypatch):
    from ouroboros import chronicle_store

    root, _ = installation
    store = ChronicleStore(root)
    record = _write_record(store, 'Current story')
    before = store.log_path.read_bytes()
    probed = False

    def cold_tier(path, *, probe=True):
        nonlocal probed
        assert path == store.lock_path
        if probe:
            probed = True
        return not probed  # an unknown directory looks enforced until the first probe

    monkeypatch.setattr(chronicle_store, 'kernel_file_locks_enforced', cold_tier)
    ident = 'record:' + record['id']
    assert ident in {row['id'] for row in reader_memory.list_items(root)['items']}
    assert reader_memory.read_item(root, ident)['text'] == 'Current story'
    assert probed and store.log_path.read_bytes() == before and not store.lock_path.exists()


@pytest.mark.parametrize("missing", [False, True])
def test_stale_or_missing_chronicle_index_is_a_gap_not_repaired_by_reader(installation, missing):
    root, _ = installation
    store = ChronicleStore(root)
    record = _write_record(store, "A retained record.")
    if missing:
        store.index_path.unlink()
    else:
        with store.log_path.open("ab") as fp:
            fp.write(b"\n")
    before = _snapshot(root)
    page = reader_memory.list_items(root)
    assert "index is missing" in page["notice"]
    assert "index is missing" in reader_memory.read_item(root, "chronicle")["text"]
    with pytest.raises(RuntimeError, match='index is missing'):
        reader_memory.read_item(root, "record:" + record["id"])
    assert _snapshot(root) == before


def test_bounded_pages_walk_both_sources_and_search_uses_the_right_cursor(installation, monkeypatch):
    root, _ = installation
    monkeypatch.setattr(reader_memory, "_PAGE", 2)
    store = ChronicleStore(root)
    expected = set()
    for i in range(5):
        retained = " Sole Match" if i == 4 else ""
        record = _write_record(store, f"Record {i}{retained}.")
        _note(root, f"note-{i}", f"# Note {i}{retained}\n")
        if retained:
            expected.update({"record:" + record["id"], f"note:note-{i}"})
    first = reader_memory.list_items(root, query="Sole Match")
    assert not first["items"] and first["next_cursor"]
    with pytest.raises(ValueError, match="cursor"):
        reader_memory.list_items(root, query="Other", cursor=first["next_cursor"])
    second = reader_memory.list_items(root, query="Sole Match", cursor=first["next_cursor"])
    assert not second["items"] and second["next_cursor"]
    last = reader_memory.list_items(root, query="Sole Match", cursor=second["next_cursor"])
    assert {row["id"] for row in last["items"]} == expected
    assert not last["next_cursor"]


@pytest.mark.parametrize("bad", ["", "../settings.json", "workpad:other", "note:../outside", "note:foo/../outside",
                                  "note:/absolute", "note:foo\\bar", "note:index-full", "note:foo\x00bar", "record:"])
def test_only_namespaced_documents_are_admitted(installation, bad):
    root, _ = installation
    with pytest.raises(ValueError):
        reader_memory.read_item(root, bad)


def test_a_core_or_shelf_link_cannot_read_other_data(installation):
    root, repo = installation
    secret = root / "settings.json"
    secret.write_text("never an owner memory source", encoding="utf-8")
    mem = Memory(root)
    identity = mem.identity_path()
    identity.parent.mkdir()
    try:
        identity.symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this test filesystem")
    (repo / "BIBLE.md").symlink_to(secret)
    shelf = root / "memory" / "knowledge"
    shelf.mkdir()
    (shelf / "redirect.md").symlink_to(secret)
    for item in ("identity", "constitution", "note:redirect"):
        with pytest.raises(RuntimeError):
            reader_memory.read_item(root, item)
    assert "note:redirect" not in {row["id"] for row in reader_memory.list_items(root)["items"]}


def test_missing_note_and_unreadable_note_are_distinct(installation):
    root, _ = installation
    _note(root, 'damaged', 'test').write_bytes(b'\xff')
    with pytest.raises(RuntimeError):
        reader_memory.read_item(root, 'note:damaged')
    with pytest.raises(FileNotFoundError):
        reader_memory.read_item(root, 'note:absent')


def test_malformed_note_discloses_metadata_gap_but_keeps_its_text(installation):
    root, _ = installation
    text = "---\ntitle: [broken\n---\n# The still readable text\n"
    _note(root, "damaged", text)
    page = reader_memory.list_items(root, query="damaged")
    assert page["items"][0]["detail"] == "Metadata unavailable"
    got = reader_memory.read_item(root, "note:damaged")
    assert "metadata is unavailable" in got["notice"] and got["text"] == text


def test_recognized_credentials_are_masked_in_document_title_body_and_search(installation, monkeypatch):
    root, _ = installation
    configured = "synthetic-test-secret-literal"
    shaped = "sk-abcdef0123456789testtesttest"
    monkeypatch.setattr(redaction, "configured_secret_values", lambda: (configured,))
    exact = f"---\ntitle: A title mentioning {configured}\n---\n# Notes\n\nCredential {shaped} in a paragraph.\n"
    _note(root, "credential-example", exact)
    doc = reader_memory.read_item(root, "note:credential-example")
    assert "Sensitive values were masked." in doc["notice"]
    assert configured not in doc["title"] and configured not in doc["text"] and shaped not in doc["text"]
    assert " in a paragraph." in doc["text"]
    assert not reader_memory.list_items(root, query=configured)["items"]
    assert _snapshot(root)["memory/knowledge/credential-example.md"][0].decode() == exact
