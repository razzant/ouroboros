"""#4468 acceptance (v2): after real packing, the last emergency receipt opens every earlier source through read_file.

One synthetic conversation: a legacy full-checkpoint ``host_copies`` receipt written by the pre-#4468 producer
itself (loaded from the candidate's baseline commit), then two new removed-rows receipts. With no authored note a
fresh card stands at the earliest removed position, the receipt it absorbs; every index is asserted from the inputs.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
from copy import deepcopy

from ouroboros import context_compaction as cc
from ouroboros import evidence_packs as packs
from ouroboros import maintenance
from ouroboros.artifacts import task_artifact_dir_path
from ouroboros.context_budget import bound_host_row
from ouroboros.context_source_view import HOST_COPIES_SOURCE_KIND, emergency_address_view
from ouroboros.loop_messages import CONTEXT_FACTS_NAME
from ouroboros.peer_roster import ROSTER_SNAPSHOT_NAME
from ouroboros.tools.core import _read_file
from ouroboros.tools.core_file_tools import delivered_source_prefix
from ouroboros.tools.registry import ToolContext
from tests._context_reclaim_fixtures import _owner, _request
from tests.test_evidence_packs import _result
from tests.test_evidence_packs import root as _evidence_root

root = _evidence_root  # the pack suite's disposable data root; clears the pack reader cache around the test

REPO = pathlib.Path(__file__).resolve().parents[1]
BASELINE = "1697e038b51132988ed3ef9891440cd1691c4c9d"  # the candidate's base: the producer before #4468
TASK = "host-copies-chain"
KEPT = "kept-dialogue-canary"
PAGE = 4_000


def _baseline_producer():
    """The old ``emergency_address_view`` itself, so the legacy receipt is not re-spelled here."""
    shown = subprocess.run(["git", "show", f"{BASELINE}:ouroboros/context_source_view.py"], cwd=REPO,
                           capture_output=True, encoding="utf-8", timeout=60)
    assert shown.returncode == 0, f"no legacy producer, baseline {BASELINE} unreadable: {shown.stderr[-2000:]}"
    assert "HOST_COPIES_SOURCE_KIND" not in shown.stdout, "this baseline already writes the new receipt"
    namespace = {"__name__": "baseline_context_source_view"}
    exec(compile(shown.stdout, "baseline:context_source_view.py", "exec"), namespace)
    return namespace["emergency_address_view"]


def _state(kind, tag):
    # U+2028 stays raw in the saved JSON, so read_file numbers several lines; CR/LF stay escaped.
    return bound_host_row(kind, f"{tag}: café, Юникод\u2028next line\r\n" + f"{tag} exact obsolete state. " * 600)


def _said(text):
    return {"role": "assistant", "content": f"{KEPT}: {text}"}


def _cards(rows):
    return [row for row in rows if cc._capsule_metadata(row)[1]]


def _link(card):
    """The address as the card's visible text spells it, never from its metadata or a receipt object."""
    prefix = "Source reference: "
    line = next(line for line in card["content"][0]["text"].split("\n") if line.startswith(prefix))
    return json.loads(line.removeprefix(prefix))["checkpoint_ref"]


def _reclaim(producer, messages, drive_root):
    before = deepcopy(messages)
    view, receipt = producer(messages, _request(messages, 1), rung="host_copies",
                             drive_root=drive_root, task_id=TASK)
    assert receipt.status == "applied" and messages == before
    (card,) = _cards(view)
    assert _link(card) == receipt.checkpoint_ref
    return view, receipt.checkpoint_ref


def _read(ctx, link):
    """The link's own read_file call (whole window), then the same source in real ``max_chars`` pages."""
    assert link["read"]["tool"] == "read_file"
    call = dict(link["read"]["arguments"])
    assert (call["root"], call["path"]) == ("artifact_store", link["path"])

    def deliver(**page):
        display = _read_file(ctx, **{**call, **page})
        view = ctx.last_read_view
        assert view, display  # a refusal or a miss leaves no view
        header = display.split("\n", 1)[0]
        assert header.startswith(f"# artifact_store:{link['path']} \u2014 lines 1\u2013"), header
        assert display[view["body_start"]:].startswith(f"{view['display_map']['first_number']:>6}\t")
        assert view["source_revision"] == link["sha256"]
        return header, delivered_source_prefix(view, display, len(display))

    header, text = deliver()
    total = len(text.splitlines())
    span = f"lines 1\u2013{total} of {total}"
    assert total > 1 and header.endswith(span), header
    raw = text.encode("utf-8")
    assert (len(raw), hashlib.sha256(raw).hexdigest()) == (link["size"], link["sha256"])
    pages, cursor = [], 0
    while cursor is not None:
        header, piece = deliver(start_char=cursor, max_chars=PAGE)
        assert span in header, header
        pages.append(piece)
        more = re.search(r"next start_char=(\d+)\)$", header)
        if more:
            assert len(piece) == PAGE and int(more[1]) == cursor + PAGE, header
        cursor = int(more[1]) if more else None
    assert len(pages) > 1 and "".join(pages) == text
    return text, json.loads(text)


def test_last_receipt_opens_each_earlier_source_through_read_file_after_packing(root):
    prefix = [{"role": "system", "content": "Required core."}, {"role": "user", "content": "Inspect the result."}]
    f0, f1, f2, f3 = (_state(CONTEXT_FACTS_NAME, f"facts-{n}") for n in range(4))
    r0, r1, r2 = (_state(ROSTER_SNAPSHOT_NAME, f"roster-{n}") for n in range(3))

    first = [*prefix, f0, _said("first narration"), r0, f1, r1]
    view, legacy_ref = _reclaim(_baseline_producer(), first, root)
    second = [*view, _owner(f"{KEPT}: first owner words"), _said("second narration"), f2]
    (legacy_card,) = _cards(second)
    # The legacy pass put its card where f0, its first retired row, stood.
    assert second.index(legacy_card) == 2 and _link(legacy_card) == legacy_ref and second[3] == first[3]
    view, middle_ref = _reclaim(emergency_address_view, second, root)
    (middle_card,) = _cards(view)
    # The middle receipt stands where the legacy card it absorbs stood (second[2]); the first narration follows it.
    assert second.index(f1) == 4 and view.index(middle_card) == 2 and view[3] == first[3]
    assert _link(middle_card) == middle_ref
    third = [*view, _owner(f"{KEPT}: later owner words"), r2, f3]
    assert third.index(middle_card) == 2 and third.index(r1) == 4 and third.index(f2) == 7
    view, last_ref = _reclaim(emergency_address_view, third, root)
    (last_card,) = _cards(view)
    # The last receipt stands where the middle card stood; the rows before it and the narration after it stay.
    assert view.index(last_card) == 2 and view[:2] == third[:2] and view[3] == third[3] and _link(last_card) == last_ref

    artifacts = task_artifact_dir_path(root, TASK)
    paths = [ref["path"] for ref in (legacy_ref, middle_ref, last_ref)]
    loose = [artifacts / path for path in paths]
    assert len(set(loose)) == 3 and sorted(loose[0].parent.glob("*.json")) == sorted(loose)
    _result(root, TASK)  # the synthetic task is finished
    assert maintenance.run_job(root, "evidence_packing") == {"state": "done", "items": 1}
    assert not any(path.exists() for path in loose)
    sidecars = packs.published_generations(root, TASK)
    assert set(paths) <= {member.get("path") for sidecar in sidecars for member in sidecar["members"]}

    repo = root.parent / "repo"
    repo.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=root, task_id=TASK)
    link = _link(_cards(view)[0])  # the last visible link
    removed = []
    for source_input, ref, positions, rows in ((third, last_ref, [2, 4, 7], [middle_card, r1, f2]),
                                               (second, middle_ref, [2, 4], [legacy_card, f1])):
        assert link == ref and not (artifacts / link["path"]).exists()  # this hop is still only packed
        text, source = _read(ctx, link)
        assert (source["kind"], source["schema_version"]) == (HOST_COPIES_SOURCE_KIND, 1)
        assert link["path"].endswith(f"/host-copies-{source['selection_fingerprint']}-{link['sha256']}.json")
        assert source["observed_view_revision"] == cc.context_reclaim_transcript_sha256(source_input)
        assert source["positions"] == positions
        assert source["rows"] == rows == [source_input[i] for i in positions]
        assert "messages" not in source and KEPT not in text
        removed.extend(source["rows"])
        (card,) = _cards(source["rows"])
        link = _link(card)  # the preceding link comes only from the source just read

    assert link == legacy_ref and not (artifacts / link["path"]).exists()
    text, source = _read(ctx, link)
    original = source["messages"]
    assert link["path"] == f"source_handles/context_checkpoints/{source['selection_fingerprint']}-{link['sha256']}.json"
    assert source["observed_view_revision"] == cc.context_reclaim_transcript_sha256(first)
    assert original == first and "positions" not in source and KEPT in text and not _cards(original)
    assert [original[2], original[4]] == [f0, r0]  # what the legacy pass removed
    # Rows the new receipts removed that the first view already held, at their zero-based places there.
    assert [(original.index(row), row) for row in removed if row in original] == [(6, r1), (5, f1)]


def test_two_refusals_write_fewer_new_bytes_than_the_legacy_producer(tmp_path):
    import gzip

    # Hard to compress, spaced: gzip must not hide a duplicated transcript.
    large = " ".join(hashlib.sha256(str(n).encode()).hexdigest() for n in range(12_000))
    f0, f1, f2 = (_state(CONTEXT_FACTS_NAME, f"facts-{n}") for n in range(3))
    r0, r1 = (_state(ROSTER_SNAPSHOT_NAME, f"roster-{n}") for n in range(2))
    first = [{"role": "system", "content": "Required core."}, {"role": "user", "content": "Inspect the result."},
             f0, _said(large), r0, f1, r1]
    arrivals = [_owner(f"{KEPT}: first owner words"), _said("second narration"), f2]

    def files(drive):
        groups = {"source_handles": task_artifact_dir_path(drive, TASK) / "source_handles",
                  "observability": drive / "observability"}
        return {(group, path): path.stat().st_size for group, top in groups.items() if top.is_dir()
                for path in top.rglob("*") if path.is_file()}

    totals, written = {}, {}
    for name, producer in (("legacy", _baseline_producer()), ("latest", emergency_address_view)):
        drive = (tmp_path / name).resolve()
        drive.mkdir()
        view, new = deepcopy(first), {}
        for number, extra in enumerate(([], arrivals), start=1):
            given, seen = [*view, *deepcopy(extra)], files(drive)
            view, receipt = producer(given, _request(given, 1), rung="host_copies", drive_root=drive, task_id=TASK)
            assert receipt.status == "applied", (name, number, receipt.status)
            fresh = {key: size for key, size in files(drive).items() if key not in seen}
            assert {group for group, _path in fresh} == {"source_handles", "observability"}, (name, number)
            assert len([1 for group, _path in fresh if group == "source_handles"]) == 1, (name, number)
            for group in ("source_handles", "observability"):
                sizes = [size for (kind, _path), size in fresh.items() if kind == group]
                print(f"{name} refusal {number} {group}: {len(sizes)} new files, {sum(sizes)} bytes")
            new.update(fresh)
        assert _said(large) in view
        written[name], totals[name] = new, sum(new.values())
    print(f"total new bytes: legacy {totals['legacy']}, latest {totals['latest']}, "
          f"latest/legacy {totals['latest'] / totals['legacy']:.4f}")
    for _group, path in written["latest"]:  # neither the sources nor the registration hold the kept dialogue
        raw = path.read_bytes()
        assert KEPT.encode() not in (gzip.decompress(raw) if path.suffix == ".gz" else raw), path
    assert 0 < totals["latest"] < totals["legacy"]
