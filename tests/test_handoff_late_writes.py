"""The old server may have written before the first offline inspection."""
import hashlib
import json

import pytest

from ouroboros import dialogue_store, launch_roots, store_switch as switch, usage_journal
from supervisor import update_handoff as handoff
from tests import _update_handoff as profiles

case = profiles.case
exported = profiles.exported


def _land(c):
    profiles._save(c.receipt, c.record)
    before = profiles._snapshot(c)
    proof = handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    assert profiles._snapshot(c) == before
    tx = dict(c.future, rollback_handoff=proof)
    profiles._save(c.marker, tx)
    c.tip = profiles.BASE
    return json.loads(c.marker.read_bytes())


def _verify(c, tx, *, refused=False):
    before = profiles._snapshot(c)
    if refused:
        with pytest.raises(profiles.ERROR):
            handoff.verify(c.root, c.repo, tx)
    else:
        assert handoff.verify(c.root, c.repo, tx) is None
    assert profiles._snapshot(c) == before


def test_live_prefix_includes_earlier_bytes_and_last_dispatch_notice(exported):
    c = exported
    (c.root / launch_roots.DIALOGUE_STORE_REL).write_bytes(b"dialogue")
    (c.root / "logs").mkdir(exist_ok=True)
    steps, root = c.record["steps"], str(c.root)
    first = b'{"text":"export"}\n'
    notice = b'{"text":"notice"}\n'
    late = b'{"text":"later"}\n'
    files = {key: c.root / rel for key, rel in dialogue_store.LIVE_REL.items()}
    steps["threads"][root] = {key: {"rows": 0} for key in files}
    steps["dialogue"][root] = {key: {"rows": 1, "from": 100, "to": 120, "bytes": len(first)} for key in files}
    steps["dispatch_notices"] = {"rows": 1, "from": 120, "to": 140, "bytes": len(notice)}
    for key, path in files.items():
        path.write_bytes(b'{"text":"before"}\n' + first + (notice if key == "chat" else b""))
    tx = _land(c)
    for path in files.values():
        with path.open("ab") as stream:
            stream.write(late)
    _verify(c, tx)
    for key, term in (("chat", b"before"), ("chat", b"notice"), ("progress", b"export")):
        path = files[key]
        data = path.read_bytes()
        path.write_bytes(data.replace(term, b"x" * len(term)))
        _verify(c, tx, refused=True)
        path.write_bytes(data)
    original = files["chat"].read_bytes()
    files["chat"].write_bytes(b"short")
    _verify(c, tx, refused=True)
    files["chat"].write_bytes(original)
    _verify(c, tx)
    # The target writes JSONL only. Its backing SQLite snapshot must still be frozen.
    (c.root / launch_roots.DIALOGUE_STORE_REL).write_bytes(b"dialogue changed")
    _verify(c, tx, refused=True)


def _export_usage(c, rows, watermark):
    ledger = c.root / switch.LEDGER_REL
    retired = ledger.with_name("usage.sqlite.exported-20260101T000002Z")
    retired.write_bytes(b"retired usage")
    data = usage_journal.journal_bytes(rows)
    ledger.write_bytes(data)
    c.record["steps"]["money"] = dict(
        status="completed", completed_at=profiles.EXPORTED, store_retired_as=retired.name,
        marker=usage_journal.journal_marker(rows), pre_export_as=None,
        journal=dict(path=str(ledger), size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    profiles._save(c.root / usage_journal.IMPORT_REL, watermark)
    profiles._save(c.receipt, c.record)
    return ledger, retired


def _payments(attempt, after=0):
    row = dict(kind="attempt", attempt_id=attempt, state="settled", cost_usd=0.125, cost_final=True,
               task_id="t", root_task_id="t", provider="api", model="model", ts=profiles.EXPORTED)
    rows = usage_journal.export_rows(None, [], [(row, row["ts"], row["ts"])], {})
    return [dict(item, seq=item["seq"] + after) for item in rows]


def _published_payments(c):
    _, watermark = usage_journal.legacy_candidates(([], {}, {}), set())
    ledger, _ = _export_usage(c, _payments("a"), watermark)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[0, 3]))
    return ledger


def test_usage_append_needs_exact_export_and_dense_sequence(exported):
    c = exported
    events = [{"task_id": task, "cost": 0.125, "_legacy_line": i} for i, task in enumerate(("one", "two"), 1)]
    rows, watermark = usage_journal.legacy_candidates((events, {}, {}), set())
    rows = usage_journal.export_rows(None, [], [(row, None, None) for row in rows], {})
    first, late = (usage_journal.journal_bytes([row]) for row in rows)
    ledger, _ = _export_usage(c, rows[:1], watermark)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[0, 1]))
    ledger.write_bytes(first + late)
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    ledger.write_bytes(first)
    tx = _land(c)
    ledger.write_bytes(first + late)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[0, 2]))
    _verify(c, tx)
    profiles._save(c.state, c.primary)
    _verify(c, tx, refused=True)
    for marker in ([0, 3], [1, 2], [0, 0], [0, True]):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _verify(c, tx, refused=True)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[0, 1]))
    _verify(c, tx)
    duplicate = usage_journal.journal_bytes([dict(rows[1], attempt_id=rows[0]["attempt_id"])])
    for bad in (first.replace(b"one", b"new") + late, first + first, first + late[:-1], first[:-1], first + duplicate):
        ledger.write_bytes(bad)
        _verify(c, tx, refused=True)


@pytest.mark.parametrize("kept", [False, True])
def test_binding_extension_preserves_order_values_and_header(exported, kept):
    c = exported
    doc = json.loads(c.bindings.read_bytes())
    old = doc["bindings"]
    new = {"a": {"task_id": "a", "project_id": "other"}}
    extended = dict(doc, bindings={**old, **new})
    if kept:
        c.record["steps"]["bindings"] = dict(status="legacy_file_kept", door="boot_smoke_rollback",
                                             at=profiles.EXPORTED, path=str(switch.store_bindings.LEGACY_REL))
    else:
        profiles._save(c.bindings, extended)
        with pytest.raises(profiles.ERROR):
            handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
        profiles._save(c.bindings, doc)
    tx = _land(c)
    profiles._save(c.bindings, extended)
    _verify(c, tx)
    for bad in (dict(extended, extra=True), dict(doc, bindings={**new, **old}), dict(doc, bindings=new),
                dict(doc, bindings={"t": dict(old["t"], project_id="other"), **new})):
        profiles._save(c.bindings, bad)
        _verify(c, tx, refused=True)
    c.bindings.write_bytes(b'{"_schema_version":1,"bindings":{"t":{"task_id":"t","project_id":"room"},'
                           b'"a":{"project_id":"other"},"t":{"project_id":"other"}}}')
    _verify(c, tx, refused=True)


def test_kept_binding_with_large_inline_text_and_duplicate_key(exported):
    c = exported
    c.record["steps"]["bindings"] = dict(status="legacy_file_kept", door="boot_smoke_rollback",
                                         at=profiles.EXPORTED, path=str(switch.store_bindings.LEGACY_REL))
    start = b'{"bindings":{"t":{"project_id":"room","source_text":"'
    value = start + b"x" * (65535 - len(start)) + '雪"}'.encode()
    c.bindings.write_bytes(value + b'}}')
    tx = _land(c)
    c.bindings.write_bytes(value + b',"new":{"project_id":"other"}}}')
    _verify(c, tx)
    c.bindings.write_bytes(value + b',"new":{"project_id":"other","project_id":"room"}}}')
    _verify(c, tx, refused=True)


def _opening(task="t", *, same_room=False):
    from ouroboros.project_dialogue import build_owner_message_ref

    base = dict(task_id=task, project_id="room", project_chat_id=42, bound_at=profiles.REQUEST, extra=1)
    text = "original words"
    ref = build_owner_message_ref(chat_id=42 if same_room else 1, client_message_id="opening-" + task,
                                  ts=profiles.REQUEST, text=text)
    return base, dict(base, source_ref=ref, **({} if same_room else {"source_text": text}))


def _opening_export(c, rows, *, kept=False):
    doc = {"bindings": rows}
    if kept:
        c.record["steps"]["bindings"] = dict(status="legacy_file_kept", door="boot_smoke_rollback",
                                             at=profiles.EXPORTED, path=str(switch.store_bindings.LEGACY_REL))
    else:
        doc["_schema_version"] = 1
    profiles._save(c.bindings, doc)
    raw = c.bindings.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if not kept:
        c.record["steps"]["bindings"].update(rows=len(rows), size=len(raw), sha256=sha)
    # The export owner keeps the original. No task result or chat lookup is needed.
    archive = switch.store_bindings._archive_path(c.root, sha)
    archive.parent.mkdir(exist_ok=True)
    archive.write_bytes(raw)
    return _land(c), archive


def _rewrite(c, **rows):
    profiles._save(c.bindings, {"bindings": rows, "_schema_version": 1})


@pytest.mark.parametrize("same_room,kept", [(True, False), (False, False), (False, True)])
def test_existing_binding_can_gain_its_own_origin_without_an_append(exported, same_room, kept):
    c = exported
    base, row = _opening("private_task", same_room=same_room)
    old = base if kept else dict(base, origin_absent="post_hoc_unresolved")
    tx, _ = _opening_export(c, {"private_task": old}, kept=kept)
    assert "private_task" not in json.dumps(tx)
    _verify(c, tx)
    _rewrite(c, private_task=row)
    _verify(c, tx)
    new = dict(task_id="later", project_id="elsewhere")
    _rewrite(c, private_task=row, later=new)
    _verify(c, tx)
    ref = row["source_ref"]
    for bad in (dict(row, source_ref=dict(ref, ts="")), dict(row, source_ref=dict(ref, unexpected=True)),
                dict(row, project_id="elsewhere"), dict(row, task_id="later"), dict(row, project_chat_id=43),
                dict(row, bound_at=profiles.EXPORTED), dict(row, extra=True), dict(row, origin_absent="system"),
                dict(row, source_projectable=True if same_room else 1), dict(row, source_unknown="new"),
                dict(row, source_text="original words" if same_room else "different words"),
                {k: v for k, v in row.items() if k != ("source_ref" if same_room else "source_text")}):
        _rewrite(c, private_task=bad, later=new)
        _verify(c, tx, refused=True)


@pytest.mark.parametrize("variant", ["missing", "null_ref", "placeholder", "unreadable_ref"])
def test_legacy_copy_and_origin_are_independent(exported, variant):
    from ouroboros.store_binding_rows import _split

    c = exported
    base, row = _opening()
    if variant == "placeholder":
        old = dict(base, source_text=None, origin_absent="post_hoc_unresolved")
    else:
        if variant == "unreadable_ref":
            base["source_ref"] = {"chat_id": 1}
        elif variant == "null_ref":
            base["source_ref"] = None
        # Import splits every string, even when its legacy row has no reference.
        facts, _, digest = _split(dict(base, source_text="original words"))
        assert digest
        old = json.loads(facts)  # The copy is lost before export.
        c.record["steps"]["bindings"]["texts_missing"] = ["t"]
    tx, _ = _opening_export(c, {"t": old})
    _verify(c, tx)
    _rewrite(c, t=row)
    _verify(c, tx, refused=variant == "unreadable_ref")
    _rewrite(c, t=dict(row, project_id="elsewhere"))
    _verify(c, tx, refused=True)


@pytest.mark.parametrize("text", ["earlier copy", "", 3, None])
def test_same_room_enrichment_keeps_independent_legacy_copy(exported, text):
    base, row = _opening(same_room=True)
    tx, _ = _opening_export(exported, {"t": dict(base, source_text=text)})
    _rewrite(exported, t=dict(row, source_text=text))
    _verify(exported, tx)
    for changed in (row, dict(row, source_text="original words")):
        _rewrite(exported, t=changed)
        _verify(exported, tx, refused=True)


def test_changed_origin_does_not_recook_unchanged_legacy_media(exported):
    base, row = _opening()
    earlier = dict(source_attachments=[{"legacy": "untouched"}], source_channel="old")
    tx, _ = _opening_export(exported, {"t": dict(base, **earlier)})
    _rewrite(exported, t=dict(row, **earlier))
    _verify(exported, tx)
    _rewrite(exported, t=dict(row, **earlier, source_text="wrong copy"))
    _verify(exported, tx, refused=True)
    _rewrite(exported, t=dict(row, source_attachments=[{"legacy": "edited"}], source_channel="old"))
    _verify(exported, tx, refused=True)


def test_missing_opening_cannot_name_an_intact_copy(exported):
    _, row = _opening()
    exported.record["steps"]["bindings"]["texts_missing"] = ["t"]
    with pytest.raises(ValueError, match="Missing opening"):
        _opening_export(exported, {"t": row})


def test_cross_room_origin_keeps_only_the_writers_copy_fields(exported):
    from ouroboros.answer_facts import OWNER_FORWARD

    c = exported
    base, row = _opening()
    tx, _ = _opening_export(c, {"t": base})
    attachment = dict(name="note.txt", kind="file", mime="text/plain", size=7, sha256="a" * 64,
                      upload="1" * 32 + "_note.txt", mtime_ns=123)
    copied = dict(row, source_attachments=[attachment], source_channel="web", source_text_placeholder=True)
    _rewrite(c, t=copied)
    _verify(c, tx)
    typed = dict(copied, source_ref=dict(row["source_ref"], row_sha256="a" * 64),
                 source_input={"source": OWNER_FORWARD, "content": "forwarded words"})
    for visible in (False, True):
        _rewrite(c, t=dict(typed, source_projectable=visible))
        _verify(c, tx)
    for bad in (dict(row, source_channel="web"), dict(row, source_attachments=[attachment]),
                dict(copied, source_attachments=[dict(attachment, path="foreign")]),
                dict(copied, source_attachments=attachment), dict(copied, source_channel=1),
                dict(copied, source_text_placeholder=1), dict(typed, source_input={"unrecognized": "value"})):
        _rewrite(c, t=bad)
        _verify(c, tx, refused=True)


def test_every_changed_binding_must_gain_its_first_origin_in_place(exported):
    c = exported
    first, a = _opening("a")
    second, b = _opening("b", same_room=True)
    _, bound = _opening("bound")
    tx, _ = _opening_export(c, dict(a=first, b=second, bound=bound))
    assert "original words" not in json.dumps(tx) and "opening-bound" not in json.dumps(tx)
    _rewrite(c, a=a, b=b, bound=bound)
    _verify(c, tx)
    # Matching words cannot replace a recorded address, even beside two valid upgrades.
    for bad in (dict(a=a, b=dict(b, project_id="other"), bound=bound),
                dict(a=a, b=b, bound=dict(bound, source_ref=a["source_ref"])),
                dict(b=b, a=a, bound=bound), dict(a=a, b=b)):
        _rewrite(c, **bad)
        _verify(c, tx, refused=True)
    profiles._save(c.bindings, dict(_schema_version=1, bindings=dict(a=a, b=b, bound=bound), extra=True))
    _verify(c, tx, refused=True)


def test_enrichment_needs_the_exact_export_at_its_content_address(exported, monkeypatch):
    c = exported
    base, row = _opening()
    tx, archive = _opening_export(c, {"t": base}, kept=True)
    raw = archive.read_bytes()
    archive.unlink()
    _rewrite(c, t=row)
    _verify(c, tx, refused=True)
    archive.write_bytes(raw[:-1] + b" ")  # same length and values, different bytes
    _verify(c, tx, refused=True)
    archive.write_bytes(raw)  # another attempt may already have kept these exact bytes
    _verify(c, tx)
    step = c.record["steps"]["bindings"]
    prior = tx["rollback_handoff"]["prefixes"]["bindings"]
    for bad in (dict(size=len(raw) + 1), dict(ordered_sha256="0" * 64)):
        with pytest.raises(ValueError):
            handoff._bindings(c.root, step, prior=dict(prior, **bad), verifying=True)
    monkeypatch.setattr(switch.store_bindings, "_archive_path", lambda *_: pytest.fail("invalid archive address"))
    for bad in (dict(sha256="../" + "a" * 61), dict(size=True), dict(size=0), dict(rows=True)):
        with pytest.raises(ValueError):
            handoff._bindings(c.root, step, prior=dict(prior, **bad), verifying=True)


def test_enrichment_refuses_linked_archive_directory_or_file(exported):
    c = exported
    base, row = _opening()
    tx, archive = _opening_export(c, {"t": base})
    _rewrite(c, t=row)
    other = archive.parent.rename(c.root / "other")
    try:
        archive.parent.symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("directory links unavailable")
    _verify(c, tx, refused=True)
    archive.parent.unlink()
    archive.parent.mkdir()
    archive.symlink_to(other / archive.name)
    _verify(c, tx, refused=True)


def test_inline_does_not_read_exports(case, monkeypatch):
    c = case

    def unexpected(*args, **kwargs):
        pytest.fail("inspected an export for compatible readers")

    monkeypatch.setattr(handoff.offline, "file_digest", unexpected)
    monkeypatch.setattr(handoff, "_steps", unexpected)
    profiles._finish(c, profiles._observe(c))


def _refuse_prepare(c):
    profiles._save(c.receipt, c.record)
    before = profiles._snapshot(c)
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    assert profiles._snapshot(c) == before


def test_first_journal_after_no_export_starts_at_one_and_leaves_the_file_alone(exported, monkeypatch):
    c = exported
    ledger = c.root / switch.LEDGER_REL
    first = dict(seq=1, ts=profiles.EXPORTED, attempt_id="a", state="reserved")
    rows = [first, dict(first, seq=2, state="dispatched"),
            dict(first, seq=3, attempt_id="b", kind="subscription_session", state="settled"),
            dict(first, seq=4, state="released", reason="before_dispatch_failed:cancelled")]
    data = usage_journal.journal_bytes(rows)
    ledger.write_bytes(data)
    _refuse_prepare(c)
    ledger.unlink()
    tx = _land(c)
    monkeypatch.setattr(usage_journal, "read_journal_records", lambda *_: pytest.fail("may truncate a tail"))
    _verify(c, tx)
    ledger.write_bytes(data)
    _verify(c, tx)  # The background projection has not run yet.
    for marker in ([0, 0], [0, 2], [0, 4]):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _verify(c, tx)
    for marker in ([1, 4], [0, 5], [0, -1], [False, 1], [0, True], 1, None):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _verify(c, tx, refused=True)
    profiles._save(c.state, c.primary)
    for patch in (dict(seq=True), dict(seq=2), dict(state="settled"), dict(attempt_id=""),
                  dict(kind="usage_baseline", state="settled"), dict(pre_compaction_seq=1),
                  dict(compaction_epoch=1), dict(_schema_version=True), dict(cost_usd=-1)):
        ledger.write_bytes(usage_journal.journal_bytes([dict(first, **patch)]))
        _verify(c, tx, refused=True)
    for bad in (b"", data[:-1], data + b"{", data + data,
                usage_journal.journal_bytes([first, dict(first, seq=2)])):
        ledger.write_bytes(bad)
        _verify(c, tx, refused=True)
    ledger.write_bytes(data)
    (c.root / switch.usage_store.STORE_REL).write_bytes(b"unexpected")
    _verify(c, tx, refused=True)


def test_late_payment_preserves_the_original_decimal_for_transition_validation(exported, monkeypatch):
    from ouroboros import usage_ledger
    from ouroboros._usage_money import durable_literals

    tx = _land(exported)
    raw = b'{"seq":1,"attempt_id":"a","state":"settled","kind":"subscription_session",' \
          b'"cost_usd":0.1234567890123456789}\n'
    (exported.root / switch.LEDGER_REL).write_bytes(raw)
    validate = usage_ledger.validate_transition
    seen = []

    def capture(row, *args, **kwargs):
        seen.append(durable_literals(row)["cost_usd"])
        return validate(row, *args, **kwargs)

    monkeypatch.setattr(usage_ledger, "validate_transition", capture)
    _verify(exported, tx)
    assert seen == ["0.1234567890123456789"]


def test_no_journal_cannot_explain_prior_spend_or_lose_a_saved_marker(exported):
    c = exported
    for marker in ([0, 1], [1, 0], [0, False]):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _refuse_prepare(c)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[0, 0]))
    tx = _land(c)
    _verify(c, tx)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[0, 1]))
    _verify(c, tx, refused=True)
    profiles._save(c.state, c.primary)
    _verify(c, tx, refused=True)


def test_empty_install_keeps_any_preexisting_import_even_without_a_journal(exported):
    c = exported
    path = c.root / usage_journal.IMPORT_REL
    _, watermark = usage_journal.legacy_candidates(([], {}, {}), set())
    profiles._save(path, watermark)
    tx = _land(c)
    _verify(c, tx)
    path.unlink()
    _verify(c, tx, refused=True)
    profiles._save(path, dict(watermark, legacy_usage_count=1))
    _verify(c, tx, refused=True)


def test_completed_usage_export_needs_the_same_completed_import(exported):
    c = exported
    _published_payments(c)
    path = c.root / usage_journal.IMPORT_REL
    original = path.read_bytes()
    path.unlink()
    _refuse_prepare(c)
    invalid = dict(size=1, sha256="0" * 64, rows=3, caps={"t": {}})
    for bad in (b"{", b'{"completed":1}', b'{"completed":false,"completed":true}',
                b'{"completed":true,"exported_work_caps":{}}',
                json.dumps(dict(completed=True, exported_work_caps=invalid)).encode()):
        path.write_bytes(bad)
        _refuse_prepare(c)
    path.write_bytes(original)
    tx = _land(c)
    path.unlink()
    _verify(c, tx, refused=True)
    # Two different literals with the same binary float must not share a proof.
    for cost in (b"0.0000001", b"1e-410"):
        path.write_bytes(original.replace(b'"legacy_baseline_spent_usd": 0.0', b'"legacy_baseline_spent_usd": ' + cost))
        _verify(c, tx, refused=True)
    path.write_bytes(original)
    _verify(c, tx)


def test_work_cap_decisions_stay_bound_to_the_export_after_an_append(exported):
    c = exported
    ledger = _published_payments(c)
    path = c.root / usage_journal.IMPORT_REL
    before = json.loads(path.read_bytes())
    cap = dict(billing_group_id="t", limit_usd=5, original_limit_usd=3, previous_limit_usd=4,
               revision="first", by={"task_id": "t"}, basis={"kind": "own_judgement"})
    pending = dict(cap, billing_group_id="u")
    amended = dict(cap, limit_usd=6, revision="second")
    assert all(map(usage_journal.valid_work_cap, [cap, pending, amended]))
    entry = c.record["steps"]["money"]["journal"]
    _, stamp, _ = usage_journal.plan_work_caps_export(
        c.root, before, {"t": cap, "u": {"unverified_export": pending}},
        journal_id=dict(size=entry["size"], sha256=entry["sha256"], rows=3))
    for patch in (dict(rows=True), dict(rows=2), dict(size=1), dict(sha256="0" * 64),
                  dict(unverified_caps={"t": cap}), dict(caps={"u": cap})):
        profiles._save(path, dict(before, exported_work_caps=dict(stamp, **patch)))
        _refuse_prepare(c)
    profiles._save(path, dict(before, exported_work_caps=stamp))
    tx = _land(c)
    ledger.write_bytes(ledger.read_bytes() + usage_journal.journal_bytes(_payments("b", 3)))
    _verify(c, tx)
    for changed in (before, dict(before, exported_work_caps=dict(stamp, caps={"t": amended})),
                    dict(before, exported_work_caps=dict(stamp, caps={}))):
        profiles._save(path, changed)
        _verify(c, tx, refused=True)


def _compaction(c, source, epoch, attempts, *, name=None):
    segment = c.root / usage_journal.ARCHIVE_SEGMENT_DIR_REL / (name or f"segment_ep{epoch}.jsonl")
    segment.parent.mkdir(parents=True, exist_ok=True)
    segment.write_bytes(source)
    count = len(source.splitlines())
    baseline = f"baseline-{epoch}"
    header = dict(seq=1, kind="usage_baseline", state="settled", baseline_id=baseline, attempt_id=baseline,
                  compaction_epoch=epoch, archive_rel=segment.relative_to(c.root).as_posix(),
                  source_size_bytes=len(source), source_sha256=hashlib.sha256(source).hexdigest(),
                  source_first_seq=1, source_last_seq=count, source_row_count=count,
                  retained_row_count=0, folded_row_count=count, folded_attempt_count=attempts, group_count=1)
    group = dict(seq=2, kind="usage_baseline_group", state="settled", baseline_id=baseline,
                 attempt_id=baseline + "-group", folded_attempt_count=attempts, cost_usd=0.125 * attempts,
                 cost_final=True, task_id="t", root_task_id="t", provider="api", model="model")
    return segment, header, group


def _v760_segment_name(epoch, now="2026-01-01T00:00:02.123456+00:00", suffix="deadbeef"):
    stamp = now.replace("-", "").replace(":", "").replace("+00:00", "Z")
    return f"segment_ep{epoch:04d}_{stamp}_{suffix}.jsonl"


def test_compaction_must_follow_checkout_and_keep_the_exact_export(exported, monkeypatch):
    c = exported
    ledger = _published_payments(c)
    exported_bytes = ledger.read_bytes()
    segment, header, group = _compaction(c, exported_bytes, 1, 1)
    data = usage_journal.journal_bytes([header, group])
    ledger.write_bytes(data)
    _refuse_prepare(c)
    ledger.write_bytes(exported_bytes)
    tx = _land(c)
    monkeypatch.setattr(usage_journal, "read_journal_records", lambda *_: pytest.fail("may quarantine"))
    ledger.write_bytes(data)
    _verify(c, tx)  # Projection still names the exported generation.
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[1, 2]))
    _verify(c, tx)
    for bad in (data[:-1], data + b"{", usage_journal.journal_bytes([header]),
                usage_journal.journal_bytes([header, dict(group, folded_attempt_count=2)]),
                usage_journal.journal_bytes([header, dict(group, seq=3)]),
                usage_journal.journal_bytes([header, group, dict(group, seq=3)])):
        ledger.write_bytes(bad)
        _verify(c, tx, refused=True)
    ledger.write_bytes(data)
    segment.unlink()
    _verify(c, tx, refused=True)
    other = c.root / "state/segment_ep1.jsonl"
    other.write_bytes(exported_bytes)
    ledger.write_bytes(usage_journal.journal_bytes([dict(header, archive_rel="state/segment_ep1.jsonl"), group]))
    _verify(c, tx, refused=True)
    ledger.write_bytes(data)
    segment.hardlink_to(other)
    _verify(c, tx, refused=True)


def test_compaction_chain_checks_the_entire_ancestor_and_the_exported_prefix(exported):
    import lzma

    c = exported
    ledger = _published_payments(c)
    tx = _land(c)
    # Keep one open reservation across the first compaction, then finish it.
    reservation, *rest = _payments("c", 2)
    first = ledger.read_bytes() + usage_journal.journal_bytes([*_payments("b", 3), dict(reservation, seq=7)])
    segment, header, group = _compaction(c, first, 1, 2)
    header.update(retained_row_count=1, folded_row_count=6)
    carried = dict(reservation, pre_compaction_seq=7)
    second = usage_journal.journal_bytes([header, group, carried, *rest])
    middle, head, folded = _compaction(c, second, 2, 3)
    exported_id = c.record["steps"]["money"]["journal"]
    assert usage_journal._archived_export_prefix(c.root, head, size=exported_id["size"], digest=exported_id["sha256"])
    ledger.write_bytes(usage_journal.journal_bytes([head, folded, *_payments("d", 2)]))
    for marker in ([0, 7], [1, 3], [1, 5], [2, 5]):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _verify(c, tx)
    for marker in ([0, 8], [1, 2], [1, 6], [2, 6], [3, 2]):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _verify(c, tx, refused=True)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[1, 3]))
    ledger.write_bytes(usage_journal.journal_bytes([dict(head, compaction_epoch=1), folded]))
    _verify(c, tx, refused=True)  # A linked segment from the same epoch is not a predecessor.
    ledger.write_bytes(usage_journal.journal_bytes([head, folded]))
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[2, 2]))
    segment.write_bytes(first.replace(b'"b"', b'"z"'))
    _verify(c, tx, refused=True)  # Unchanged export, changed archived suffix.
    segment.unlink()
    packed = segment.with_name(segment.name + ".xz")
    packed.write_bytes(lzma.compress(first, preset=1))
    _verify(c, tx)
    packed.write_bytes(packed.read_bytes()[:-1])
    _verify(c, tx, refused=True)
    # A consistent pair of archive hashes cannot replace the original export.
    segment.write_bytes(first.replace(b'"a"', b'"z"'))
    header["source_sha256"] = hashlib.sha256(segment.read_bytes()).hexdigest()
    middle.write_bytes(usage_journal.journal_bytes([header, group, carried, *rest]))
    head["source_sha256"] = hashlib.sha256(middle.read_bytes()).hexdigest()
    ledger.write_bytes(usage_journal.journal_bytes([head, folded]))
    _verify(c, tx, refused=True)


def test_compaction_accepts_v760_utc_segment_names_and_refuses_bad_names(exported):
    import lzma

    c = exported
    ledger = _published_payments(c)
    exported_bytes = ledger.read_bytes()
    tx = _land(c)
    first_name = _v760_segment_name(1)
    second_name = _v760_segment_name(2, "2026-01-01T00:00:03+00:00", "cafebabe")
    assert "+0000_" in first_name and "+0000_" in second_name
    segment, header, group = _compaction(c, exported_bytes, 1, 1, name=first_name)
    first_gen = usage_journal.journal_bytes([header, group, *_payments("b", 2)])
    ledger.write_bytes(first_gen)
    _verify(c, tx)
    for bad_name in ("segment_ep0001_20260101T000002+0300_deadbeef.jsonl", "segment_+0000.jsonl",
                     "segment_ep1+bad.jsonl", "archive_ep0001_20260101T000002+0000_deadbeef.jsonl"):
        bad_file = segment.with_name(bad_name)
        bad_file.write_bytes(exported_bytes)
        ledger.write_bytes(usage_journal.journal_bytes(
            [dict(header, archive_rel=bad_file.relative_to(c.root).as_posix()), group]))
        _verify(c, tx, refused=True)
        bad_file.unlink()
    packed = segment.with_name(segment.name + ".xz")
    packed.write_bytes(lzma.compress(exported_bytes, preset=1))
    segment.unlink()
    ledger.write_bytes(usage_journal.journal_bytes(
        [dict(header, archive_rel=packed.relative_to(c.root).as_posix()), group]))
    _verify(c, tx, refused=True)  # Header must still name the .jsonl segment, not .jsonl.xz.
    _, head, folded = _compaction(c, first_gen, 2, 2, name=second_name)
    exported_id = c.record["steps"]["money"]["journal"]
    assert usage_journal._archived_export_prefix(c.root, head, size=exported_id["size"], digest=exported_id["sha256"])
    ledger.write_bytes(usage_journal.journal_bytes([head, folded]))
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[2, 2]))
    _verify(c, tx)


@pytest.mark.parametrize("empty_export", [False, True])
def test_compaction_after_zero_start_preserves_absence_watermark_and_transitions(exported, empty_export):
    import lzma

    c = exported
    ledger = c.root / switch.LEDGER_REL
    _, watermark = usage_journal.legacy_candidates(([], {}, {}), set())
    retired = None
    if empty_export:
        ledger, retired = _export_usage(c, [], watermark)
    early_seg, early_hdr, early_grp = _compaction(
        c, usage_journal.journal_bytes(_payments("early")), 1, 1, name=_v760_segment_name(1))
    ledger.write_bytes(usage_journal.journal_bytes([early_hdr, early_grp]))
    _refuse_prepare(c)
    early_seg.unlink()
    if empty_export:
        ledger.write_bytes(b"")
        c.record["steps"]["money"]["journal"]["sha256"] = "0" * 64
        _refuse_prepare(c)
        c.record["steps"]["money"]["journal"]["sha256"] = hashlib.sha256().hexdigest()
    else:
        ledger.write_bytes(b"")
        _refuse_prepare(c)
        ledger.unlink()
    tx = _land(c)
    _verify(c, tx)
    if empty_export:
        ledger.unlink()
        _verify(c, tx, refused=True)
        ledger.write_bytes(b"")
        _verify(c, tx)
    else:
        ledger.write_bytes(b"")
        _verify(c, tx, refused=True)

    reservation, *rest = _payments("c", 2)
    first = usage_journal.journal_bytes([*_payments("a"), *_payments("b", 3), dict(reservation, seq=7)])
    segment, header, group = _compaction(c, first, 1, 2, name=_v760_segment_name(1))
    header.update(retained_row_count=1, folded_row_count=6)
    carried = dict(reservation, pre_compaction_seq=7)
    second = usage_journal.journal_bytes([header, group, carried, *rest])
    middle, head, folded = _compaction(
        c, second, 2, 3, name=_v760_segment_name(2, "2026-01-01T00:00:03+00:00", "cafebabe"))
    live = usage_journal.journal_bytes([head, folded, *_payments("d", 2)])
    ledger.write_bytes(live)
    _verify(c, tx)  # State projection has not written usage_ledger_high_water_seq yet.
    packed = segment.with_name(segment.name + ".xz")
    packed.write_bytes(lzma.compress(first, preset=1))
    segment.unlink()
    for marker in ([0, 0], [0, 3], [0, 7], [1, 3], [1, 5], [2, 2], [2, 5]):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _verify(c, tx)
    for marker in ([0, 8], [1, 2], [1, 6], [2, 1], [2, 6], [3, 2]):
        profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        _verify(c, tx, refused=True)
    profiles._save(c.state, dict(c.primary, usage_ledger_high_water_seq=[2, 5]))

    def rebuild_with_base(rows_zero):
        raw_zero = usage_journal.journal_bytes(rows_zero)
        packed.write_bytes(lzma.compress(raw_zero, preset=1))
        total = len(rows_zero)
        bad_header = dict(header, source_size_bytes=len(raw_zero),
                          source_sha256=hashlib.sha256(raw_zero).hexdigest(),
                          source_last_seq=total, source_row_count=total,
                          retained_row_count=0, folded_row_count=total)
        raw_one = usage_journal.journal_bytes([bad_header, group])
        middle.write_bytes(raw_one)
        bad_head = dict(head, source_size_bytes=len(raw_one),
                        source_sha256=hashlib.sha256(raw_one).hexdigest(),
                        source_last_seq=2, source_row_count=2, folded_row_count=2, folded_attempt_count=2)
        ledger.write_bytes(usage_journal.journal_bytes(
            [bad_head, dict(folded, folded_attempt_count=2, cost_usd=0.25), *_payments("d", 2)]))

    for bad_zero in (
        [dict(_payments("a")[-1], seq=1), *_payments("b", 1)],
        [*_payments("a"), dict(_payments("a")[-1], seq=4), *_payments("b", 4)],
        [dict(_payments("a")[0], pre_compaction_seq=1), *_payments("a")[1:], *_payments("b", 3)],
    ):
        rebuild_with_base(bad_zero)
        _verify(c, tx, refused=True)

    packed.write_bytes(lzma.compress(first, preset=1))
    middle.write_bytes(second)
    ledger.write_bytes(live)
    _verify(c, tx)
    watermark_path = c.root / usage_journal.IMPORT_REL
    if empty_export:
        saved_watermark = watermark_path.read_bytes()
        watermark_path.unlink()
        _verify(c, tx, refused=True)
        profiles._save(watermark_path, dict(watermark, legacy_usage_count=1))
        _verify(c, tx, refused=True)
        watermark_path.write_bytes(saved_watermark)
        retired.unlink()
        _verify(c, tx, refused=True)
    else:
        profiles._save(watermark_path, watermark)
        _verify(c, tx)
        profiles._save(watermark_path, dict(watermark, completed=False))
        _verify(c, tx, refused=True)
        cap = dict(billing_group_id="t", limit_usd=5, original_limit_usd=3, previous_limit_usd=4,
                   revision="first", by={"task_id": "t"}, basis={"kind": "own_judgement"})
        profiles._save(watermark_path, dict(watermark, exported_work_caps=dict(
            size=0, sha256=hashlib.sha256().hexdigest(), rows=0, caps={"t": cap})))
        _verify(c, tx, refused=True)


@pytest.mark.parametrize("verified_cap", [True, False])
def test_empty_export_work_caps_refuse_compaction_unless_already_unverified(exported, verified_cap):
    c = exported
    _, before = usage_journal.legacy_candidates(([], {}, {}), set())
    ledger, _ = _export_usage(c, [], before)
    path = c.root / usage_journal.IMPORT_REL
    cap = dict(billing_group_id="t", limit_usd=5, original_limit_usd=3, previous_limit_usd=4,
               revision="first", by={"task_id": "t"}, basis={"kind": "own_judgement"})
    entry = c.record["steps"]["money"]["journal"]
    _, stamp, _ = usage_journal.plan_work_caps_export(
        c.root, before, {"t": cap if verified_cap else {"unverified_export": cap}},
        journal_id=dict(size=entry["size"], sha256=entry["sha256"], rows=0))
    profiles._save(path, dict(before, exported_work_caps=stamp))
    tx = _land(c)
    _verify(c, tx)
    _, header, group = _compaction(
        c, usage_journal.journal_bytes(_payments("a")), 1, 1, name=_v760_segment_name(1))
    ledger.write_bytes(usage_journal.journal_bytes([header, group]))
    _verify(c, tx, refused=verified_cap)


def test_empty_export_still_requires_the_journal_and_retired_store(exported):
    c = exported
    _, watermark = usage_journal.legacy_candidates(([], {}, {}), set())
    ledger, retired = _export_usage(c, [], watermark)
    step = c.record["steps"]["money"]
    for marker in ([1, 0], [0, 1]):
        step["marker"] = marker
        _refuse_prepare(c)
    step["marker"] = [0, 0]
    tx = _land(c)
    _verify(c, tx)
    ledger.unlink()
    _verify(c, tx, refused=True)
    ledger.write_bytes(usage_journal.journal_bytes([
        dict(seq=1, ts=profiles.EXPORTED, attempt_id="legacy-1", kind="legacy_metadata", state="unresolved")]))
    _verify(c, tx)
    retired.unlink()
    _verify(c, tx, refused=True)


@pytest.mark.parametrize("fenced", [False, True])
def test_first_binding_after_no_export_needs_the_writer_header_and_a_real_append(exported, fenced):
    c = exported
    step = c.record["steps"]["bindings"] = dict(
        status="nothing_to_export", door="boot_smoke_rollback", at=profiles.EXPORTED, rows=0, path="")
    if fenced:
        step["nothing_to_export"] = True
    else:
        c.record["steps"]["facts"]["roots"] = {}
        c.record["retired"] = {}
        c.retired.unlink()
    row = dict(task_id="new", project_id="room", project_chat_id=42, bound_at=profiles.EXPORTED, origin_absent="system")
    doc = {"bindings": {"new": row}, "_schema_version": 1}
    profiles._save(c.bindings, doc)
    _refuse_prepare(c)
    c.bindings.unlink()
    tx = _land(c)
    assert "prefixes" not in tx["rollback_handoff"]
    _verify(c, tx)
    _, watermark = usage_journal.legacy_candidates(([], {}, {}), set())
    profiles._save(c.root / usage_journal.IMPORT_REL, watermark)
    _verify(c, tx)
    profiles._save(c.bindings, {"bindings": {}})
    _verify(c, tx, refused=True)
    profiles._save(c.bindings, doc)
    _verify(c, tx)
    doc["bindings"]["another"] = dict(row, task_id="another", origin_absent="mid_task_no_origin")
    profiles._save(c.bindings, doc)
    (c.root / switch.LEDGER_REL).write_bytes(usage_journal.journal_bytes([
        dict(seq=1, ts=profiles.EXPORTED, attempt_id="one", kind="external_unmetered", state="settled")]))
    _verify(c, tx)
    for bad in ({"bindings": doc["bindings"]}, dict(doc, _schema_version=True), dict(doc, _schema_version=2),
                dict(doc, extra=True), dict(doc, bindings={}), dict(doc, bindings={"other": row}),
                dict(doc, bindings={"new": {"project_id": "room"}}),
                dict(doc, bindings={"new": row, "another": dict(row, task_id="another", project_id=" ")})):
        profiles._save(c.bindings, bad)
        _verify(c, tx, refused=True)
    c.bindings.write_bytes(b'{"_schema_version":1,"bindings":{"a":{"task_id":"a","project_id":"x"},'
                           b'"a":{"task_id":"a","project_id":"y"}}}')
    _verify(c, tx, refused=True)


@pytest.mark.parametrize("nonempty", [False, True])
def test_bind_can_stamp_a_kept_file_without_replacing_its_header(exported, monkeypatch, nonempty):
    c = exported
    c.record["steps"]["bindings"] = dict(status="legacy_file_kept", door="boot_smoke_rollback",
                                         at=profiles.EXPORTED, path=str(switch.store_bindings.LEGACY_REL))
    doc = {"bindings": {"old": {"project_id": "room"}} if nonempty else {}, "retained": "original"}
    profiles._save(c.bindings, doc)
    with monkeypatch.context() as checks:
        checks.setattr(switch.store_bindings, "_archive_path", lambda *_: pytest.fail("unchanged prefix"))
        tx = _land(c)
        _verify(c, tx)
        doc["_schema_version"] = 1
        profiles._save(c.bindings, doc)
        _verify(c, tx, refused=True)  # A stamp alone is not an append.
        doc["bindings"]["first"] = dict(task_id="first", project_id="room", project_chat_id=42,
                                        bound_at=profiles.EXPORTED, origin_absent="system")
        profiles._save(c.bindings, doc)
        _verify(c, tx)
    profiles._save(c.bindings, dict(doc, retained="changed"))
    _verify(c, tx, refused=True)


@pytest.mark.parametrize("platform,first,second", [
    ("nt", 0x12345678, 0xABCD12345678), ("nt", 0xABCD12345678, 0x12345678),
    ("posix", 0x12345678, 0xABCD12345678),
])
def test_persisted_volume_serials_on_retired_and_frozen_stores(exported, monkeypatch, platform, first, second):
    """The offline reader may use another CPython than the one that prepared the handoff."""
    from types import SimpleNamespace

    c = exported
    dialogue = c.root / launch_roots.DIALOGUE_STORE_REL
    dialogue.write_bytes(b"dialogue")
    steps, root = c.record["steps"], str(c.root)
    steps["threads"][root] = {k: {"rows": 0} for k in dialogue_store.STREAMS}
    steps["dialogue"][root] = {k: {"rows": 0, "from": 0, "to": 0} for k in dialogue_store.STREAMS}
    steps["dispatch_notices"] = {"rows": 0, "from": 0, "to": 0}
    _, usage = _export_usage(c, _payments("a"), {"completed": True})
    devices = dict.fromkeys((c.retired, usage, dialogue), first)
    original = handoff.offline._regular

    def regular(path):
        info = original(path)
        if path not in devices:
            return info
        return SimpleNamespace(st_dev=devices[path], st_ino=info.st_ino, st_size=info.st_size,
                               st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns)

    monkeypatch.setattr(handoff, "os", SimpleNamespace(**{**vars(handoff.os), "name": platform}))
    monkeypatch.setattr(handoff.offline, "_regular", regular)
    tx = _land(c)
    _verify(c, tx)
    for path in devices:
        devices[path] = second
        _verify(c, tx, refused=platform == "posix")
        devices[path] = second ^ 1
        _verify(c, tx, refused=True)
        devices[path] = first
    _verify(c, tx)
