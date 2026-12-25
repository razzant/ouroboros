"""``review_change(subject="result")``: one review machinery for a change and for a task's result.

Every seat of a result wave answers one question — does this task's result do what was asked — over
a subject frozen at the call (what was asked, the reply, what the task produced, the host-attested
verification). The wave is review_change's own: the same panel rules, $0 reuse of the same subject,
the ledger record, and its own paid-cycle count beside change reviews. Task review Off refuses it.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import ouroboros.review_substrate as substrate
from ouroboros import review_ledger
from ouroboros.tools.review_change import ReviewChangeArgumentError, parse_request, run_review_change
from tests import _contributor_packet_shared as shared
from tests._review_session_route_shared import (  # noqa: F401
    FakeGateway,
    _owned_gateway_uses_each_test_transport,
    _terminal_detail,
)
from tests._review_session_route_shared import (
    fake_route as _fake_route,
)
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
from tests.test_review_change_end_to_end import _foreign_project

fake_route = _fake_route  # the shared offline Claudexor fixture, requested by name below

CRITICAL = '[{"item": "missing_section", "verdict": "FAIL", "severity": "critical", "reason": "The question asked for three findings; the reply gives two."}]'


def _seam(sends, answers=None):
    answers = answers or {}

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        actor.raw_text = answers.get(slot.slot_id, "[]")  # contract A: [] is a clean answer
        return actor

    return shared.golden_physical_seam(sends, answer=answer)


def _reply(ctx, text):
    ctx._delivery_candidate = SimpleNamespace(full_text=text)


def _export_split_drive_blob(ctx, payload):
    """Use the MCP projection that registers an embedded resource in the execution store (its canonical twin aside)."""
    import base64

    mcp_types = pytest.importorskip("mcp.types")
    from ouroboros.mcp_result_images import project_returned
    from ouroboros.tools.tool_result import ToolResult

    raw = mcp_types.CallToolResult(content=[mcp_types.EmbeddedResource(
        type="resource", resource=mcp_types.BlobResourceContents(
            uri="file:///unread-export.zip", mimeType="application/zip",
            blob=base64.b64encode(payload).decode("ascii")))])
    cfg = SimpleNamespace(id="fixture", auth_token="", url="", secret_values=(), transport="stdio")
    result = project_returned(ToolResult(status="ok", code="OK", text=""), raw, ctx, cfg, "export")
    assert result is not None and result.status == "ok" and "task artifact " in result.text
    return result


def test_split_drive_mcp_blob_enters_required_result_and_changes_subject(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.tools import review_result as rr

    ctx = _floor_ctx(tmp_path, monkeypatch)
    canonical = ctx.drive_root
    ctx.drive_root = tmp_path / "child-drive"
    ctx.budget_drive_root = canonical
    ctx.task_attempt = 1
    answer = "The export is ready."

    _export_split_drive_blob(ctx, b"PK\x03\x04first export")
    first = rr.produced_material(ctx)
    assert len(first["files"]) == 1 and first["issues"] == []  # one production, though its bytes are kept twice
    assert Path(first["files"][0]["path"]).is_relative_to(ctx.drive_root)
    assert first["files"][0]["sha256"] == hashlib.sha256(b"PK\x03\x04first export").hexdigest()
    original = rr.result_subject(ctx, SimpleNamespace(answer=answer), governance_root=ctx.repo_dir)

    _export_split_drive_blob(ctx, b"PK\x03\x04second export")
    second = rr.produced_material(ctx)
    assert len(second["files"]) == 2 and second["issues"] == []
    changed = rr.result_subject(ctx, SimpleNamespace(answer=answer), governance_root=ctx.repo_dir)
    assert changed.diff_sha != original.diff_sha and changed.tree_sha != original.tree_sha

    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    shown, trace = [], {"tool_calls": []}
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True
    assert len(sends) == 3 and trace["review_runs"][0]["authority"] == "host_root"
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False
    assert len(sends) == 3

    store_task_artifact_bytes(ctx.drive_root, ctx.task_id, "ordinary.txt", b"child export")
    files = rr.produced_material(ctx)["files"]
    assert len(files) == 3 and any(Path(row["path"]).parent.name == ctx.task_id
                                   and Path(row["path"]).name == "ordinary.txt" for row in files)


@pytest.mark.parametrize("name, retained_paths", [
    ("report-雪.txt", ()),
    ("report-\udcff.txt", ()),
    # Saved POSIX receipts remain readable even where that filename cannot now be created.
    ("report-雪.txt", ("earlier-\udcff.txt", r"earlier-\udcff.txt", "earlier-雪.txt")),
], ids=["utf8", "byte-name", "retained-byte-receipts"])
def test_required_review_retains_exact_subject_of_named_artifact(tmp_path, monkeypatch, name, retained_paths):
    import errno
    import hashlib
    import os

    from ouroboros.artifacts import store_task_artifact_bytes, task_artifact_dir_path
    from ouroboros.outcome_receipt_store import (
        append_verification_receipt,
        publish_verification_receipt_union,
        read_verification_receipts,
        verification_receipts_path,
    )
    from ouroboros.tools import review_result as rr
    from ouroboros.tools.verify import _verify_and_record

    if "\udcff" in name and os.name != "posix":
        pytest.skip("POSIX byte filename")
    ctx = _floor_ctx(tmp_path, monkeypatch)
    data = "Findings: 雪.\n".encode("utf-8")
    try:
        store_task_artifact_bytes(ctx.drive_root, ctx.task_id, name, data)
    except OSError as exc:
        if "\udcff" in name and exc.errno in {errno.EILSEQ, errno.EINVAL}:
            pytest.skip("fixture filesystem does not create non-UTF-8 names")
        raise
    source = task_artifact_dir_path(ctx.drive_root, ctx.task_id) / name
    named = json.dumps(str(source), ensure_ascii=False).replace("\udcff", r"\udcff") if "\udcff" in name else str(source)
    observation = _verify_and_record(ctx, contract_kind="artifact_observation", artifact_paths=[str(source)])
    assert "OBSERVED" in observation and "Receipt recorded." in observation
    if retained_paths:
        replica = tmp_path / "receipt-replica"
        for path in retained_paths:
            assert append_verification_receipt(replica, ctx.task_id, {
                "status": "observed", "contract_kind": "artifact_observation", "paths": [path],
                "summary": f"observed 1 artifact(s): {path}",
            })
        assert publish_verification_receipt_union(ctx.drive_root, ctx.task_id, replica)
        canonical = verification_receipts_path(ctx.drive_root, ctx.task_id)
        saved = read_verification_receipts(ctx.drive_root, ctx.task_id)
        assert canonical.read_bytes() == "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in saved).encode(
            "utf-8", "backslashreplace")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    trace, shown, answer = {"tool_calls": []}, [], r"The report is ready; \udcff is literal here."
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append)
    assert len(sends) == 3 and ": PASS." in shown[0]
    record = review_ledger.load_record(review_ledger.ledger_root(ctx), trace["review_runs"][0]["record_id"])
    digest = record["subject"]["diff_sha"]
    text = rr._retained_subject_text(ctx, digest)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == digest
    assert f"## The reply\n\n{answer}\n" in text
    digest_hex = hashlib.sha256(data).hexdigest()
    expected_copy = (
        task_artifact_dir_path(ctx.drive_root, ctx.task_id)
        / "source_handles" / "tool_results" / f"result-material-{digest_hex[:16]}-{digest_hex}.txt"
    )
    assert f"- {named} (artifact;" in text and f"exact copy: {expected_copy})" in text
    assert expected_copy.read_bytes() == data and expected_copy != source
    assert f"### {named} (the whole file shown)" in text and "Findings: 雪." in text
    assert source.read_bytes() == data
    verification = text.split("## Host-attested verification\n\n", 1)[1].strip()
    evidence = json.loads(verification)
    assert verification.encode("utf-8") == json.dumps(evidence, ensure_ascii=False, indent=1).encode(
        "utf-8", "backslashreplace")
    rows = evidence["receipts"]
    paths = [*retained_paths, str(source)]
    assert [row["paths"] for row in rows] == [[path] for path in paths]
    assert all(row["status"] == "observed" and row["reconciliation_identity"] == "artifact_paths" for row in rows)
    hashes = [row["paths_identity_sha256"] for row in rows]
    assert hashes == [hashlib.sha256(json.dumps([path], ensure_ascii=False).encode(
        "utf-8", "backslashreplace")).hexdigest() for path in paths]
    assert len(set(hashes)) == len(paths)
    assert not rr.result_review_at_delivery(ctx, answer, trace, shown.append) and len(sends) == 3


def test_subject_paths_distinguish_literal_spelling_and_keep_authored_text(tmp_path):
    from ouroboros.result_excerpts import contents_section
    from ouroboros.result_material import answer_text

    readable = tmp_path / "ordinary.txt"
    contents = r"Source spells \udcff literally; 雪."
    readable.write_text(contents, encoding="utf-8")
    names = ["/report-\udcff.txt", r"/report-\udcff.txt", "report-雪.txt"]
    rows = [{"path": name, "retained": str(readable), "kind": "artifact", "size": len(contents.encode("utf-8")),
             "sha256": "digest"} for name in names]
    reply = r"My spelling is \udcff."
    text = answer_text(reply=reply, produced={"files": rows, "contents_section": contents_section(rows, 1000)},
                       verification="none")
    text.encode("utf-8")
    labels = [r'"/report-\udcff.txt"', names[1], names[2]]
    assert reply in text and text.count(contents) == 3
    for label in labels:
        assert f"- {label} (artifact;" in text and f"### {label} (the whole file shown)" in text
    assert json.loads(labels[0]) == names[0] and rows[0]["path"] == names[0]


def test_each_delivery_is_told_its_means_as_a_fact(tmp_path, monkeypatch):
    """K14 W5: the packet seat is told, before the subject, that it holds only the text and what it was not shown, a
    constant inside the prompt's cached stable prefix while the subject stays after it; each retrieving seat that a copy
    stands alone (a page's links do not resolve beside it), in the one brief every session seat reads (#5066)."""
    from ouroboros.tools import review_result as rr

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    subject = SimpleNamespace(diff_text=rr._SUBJECT_HEAD + "asked\n\n## The reply\n\nok\n",
                              spec=SimpleNamespace(root=str(project)))
    prepared, refusal, _blocked = rr.prepare_result_review(ctx, subject)
    assert refusal is None, refusal
    prompt = prepared["prompt"]
    assert prompt.index(rr._PACKET_MEANS) < prompt.index("# THE SUBJECT") and "A copy stands alone" not in prompt
    stable = prompt[:prepared["stable_prefix_len"]]
    assert stable.endswith(rr._PACKET_MEANS) and "# THE SUBJECT" not in stable and rr._SUBJECT_HEAD not in stable
    briefs = dict(zip(prepared["row_plan"]["slot_ids"], prepared["row_plan"]["session_tasks"]))
    assert briefs["t1"] == "" and {"t2", "s1"} <= set(briefs)
    for seat in ("t2", "s1"):
        assert "A copy stands alone under its digest name" in briefs[seat], seat
        assert rr._PACKET_MEANS not in briefs[seat] and briefs[seat] == briefs["t2"], seat


def test_every_seat_answers_the_one_result_question_and_the_same_subject_is_reused_free(tmp_path, monkeypatch):
    ctx, _project = _foreign_project(tmp_path, monkeypatch)
    _reply(ctx, "The report is ready: report.md lists the three findings.")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))

    first = run_review_change(ctx, subject="result", goal="Check the report answers the question")

    assert (first["state"], first["aggregate"], first["reused"]) == ("settled", "PASS", False), first
    assert first["per_question"] == {"result": "PASS"}, "a result wave asks no change or coupling question"
    assert {tuple(row["parts"]) for row in first["rows"]} == {("result",)}
    record = review_ledger.load_record(ctx.drive_root, first["record_id"])
    assert record["surface"] == "result" and record["subject"]["kind"] == "result"
    assert sorted(send["slot_id"] for send in sends) == ["s1", "t1", "t2"]

    again = run_review_change(ctx, subject="result", goal="Check the report answers the question")
    assert again["reused"] is True and again["record_id"] == first["record_id"] and len(sends) == 3

    _reply(ctx, "The report is ready: report.md lists four findings.")
    changed = run_review_change(ctx, subject="result", goal="Check the report answers the question")
    assert changed["reused"] is False and changed["record_id"] != first["record_id"] and len(sends) == 6


def test_a_critical_finding_fails_the_result(tmp_path, monkeypatch):
    ctx, _project = _foreign_project(tmp_path, monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))

    result = run_review_change(ctx, subject="result", answer="Two findings are in report.md.")

    assert result["aggregate"] == "FAIL" and result["per_question"] == {"result": "FAIL"}
    [finding] = result["findings"]["critical_findings"]
    assert finding["seat_id"] == "t1" and finding["part"] == "result" and finding["item"] == "missing_section"


def test_task_review_off_refuses_a_result_review_before_any_seat(tmp_path, monkeypatch):
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    _reply(ctx, "Done.")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")

    with pytest.raises(ReviewChangeArgumentError, match="result review is off"):
        run_review_change(ctx, subject="result")
    assert sends == []

    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    change = run_review_change(ctx, subject="index", goal="Bump", scope="app.py")
    assert change["aggregate"] != "NOT_DISPATCHED" and sends, "change review stays available in Off"


def test_result_reviews_keep_their_own_paid_cycle_count(tmp_path, monkeypatch):
    """Two kinds of review, two counts: a change review that used the per-task ceiling never refuses an
    owed result review, and result reviews meet their own ceiling."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    assert run_review_change(ctx, subject="index", goal="Bump", scope="app.py")["aggregate"] != "NOT_DISPATCHED"

    first = run_review_change(ctx, subject="result", answer="Bumped VALUE to 2.")
    assert first["aggregate"] == "PASS" and first["dispatch_refusal"] is None

    second = run_review_change(ctx, subject="result", answer="Bumped VALUE to 2 and documented it.")
    assert second["aggregate"] == "NOT_DISPATCHED"
    assert second["dispatch_refusal"]["kind"] == "review_cycles_exhausted"


def test_result_reviews_of_one_root_share_one_allowance_wherever_their_material_lives(tmp_path, monkeypatch):
    """Two children of one root review their results from different folders (each task's own retained
    subject): they still spend the ROOT's one result allowance, never one allowance per folder."""
    ctx, _project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    root_id = str(getattr(ctx, "task_id", "") or "root-task")
    for child in ("child-a", "child-b"):
        ctx.task_id = child
        ctx.task_metadata = {**dict(getattr(ctx, "task_metadata", None) or {}), "root_task_id": root_id,
                             "parent_task_id": root_id}
        outcome = run_review_change(ctx, subject="result", answer=f"{child} wrote its summary.")
        if child == "child-a":
            assert outcome["aggregate"] == "PASS", outcome
        else:
            assert outcome["aggregate"] == "NOT_DISPATCHED", "the root's one result allowance is spent"
            assert outcome["dispatch_refusal"]["kind"] == "review_cycles_exhausted"


@pytest.mark.parametrize("args, problem", [
    ({"subject": "result", "base": "HEAD~1"}, "root, workspace_root, base and head do not apply"),
    ({"subject": "result", "coupling_only": ["x"]}, "coupling_only belongs to a change review"),
    ({"subject": "index", "answer": "Done."}, "answer belongs to subject=result"),
    ({"subject": "index", "surface": "result"}, "subject=result goes with surface=result"),
])
def test_a_result_call_that_cannot_mean_anything_is_refused_before_payment(args, problem):
    with pytest.raises(ReviewChangeArgumentError, match=problem.replace("(", r"\(").replace(")", r"\)")):
        parse_request(args)


def test_a_result_review_binds_no_workspace_target():
    """A result review reads the task's own result, so it takes no vcs binding on a workspace (a Presence
    behavior that grants review_change without a vcs root may still ask for one); change subjects stay bound."""
    from ouroboros.tools.tool_resolution import _target_binding_operation

    assert _target_binding_operation("review_change", {"subject": "result"}) is None
    assert _target_binding_operation("review_change", {"subject": "index"}) == "vcs"
    assert _target_binding_operation("review_change", {}) == "vcs"


def test_the_result_subject_implies_its_surface():
    request = parse_request({"subject": "result", "answer": "Done."})
    assert (request.surface, request.answer) == ("result", "Done.")


# --- The delivery step: binding and the Required floor ------------------------------------------

def _floor_ctx(tmp_path, monkeypatch, *, mode="required", root=True):
    ctx, _project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", mode)
    if not root:
        ctx.parent_task_id = "parent-task"
        ctx.task_metadata = {"parent_task_id": "parent-task", "root_task_id": "parent-task"}
    return ctx


def _produced_answer_protocol(monkeypatch):
    """A benchmark-style result: the adapter's answer protocol makes the answer line produced work."""
    monkeypatch.setattr("ouroboros.contracts.task_contract.answer_protocol_active", lambda ctx: True)


def test_required_reviews_a_root_result_with_produced_work_once_and_shows_its_findings_first(tmp_path, monkeypatch):
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    shown, trace = [], {"tool_calls": []}
    answer = "FINAL ANSWER: 2"

    assert result_review_at_delivery(ctx, answer, trace, shown.append) is True, "Advisory: findings first"
    assert len(sends) == 3 and "[Result review]" in shown[0] and "FAIL" in shown[0] and "You decide" in shown[0]
    [run] = trace["review_runs"]
    assert (run["surface"], run["aggregate_signal"], run["authority"]) == ("result", "FAIL", "host_root")

    assert result_review_at_delivery(ctx, answer, trace, shown.append) is False, "the mind decided: deliver"
    assert len(sends) == 3 and len(shown) == 1, "the same result is never reviewed or shown twice"


def test_a_required_root_result_is_reviewed_through_a_real_session_seat(tmp_path, monkeypatch, fake_route):
    """The Required floor on the real Claudexor session route (offline gateway): the seat is asked for the
    findings array, never the change/coupling object; its critical finding is shown before delivery, and the
    author's revised result is not reviewed again unless the author asks."""
    import json

    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    set_review_pool(monkeypatch, pool_roster(pool_seat(
        "independent", "fake-review=fake-small", kind="agent_session", access="readonly")))
    start = FakeGateway.start_run
    monkeypatch.setattr(FakeGateway, "start_run", lambda self, request, **kwargs: {
        **start(self, request, **kwargs), "runId": f"run-{len(self.start_requests)}-{len(FakeGateway.instances)}"})
    critical = {"findings": [{"item": "missing_section", "verdict": "FAIL", "severity": "critical",
                              "reason": "The question asked for three findings; the reply gives two."}]}
    monkeypatch.setattr(FakeGateway, "detail", _terminal_detail(json.dumps(critical), conformance="passed"))
    shown, trace = [], {"tool_calls": []}

    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
    assert "three findings" in shown[0], shown
    # The author's revision: the earlier version's findings are put before it once more, then it delivers.
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is True
    assert "An earlier version of your result was reviewed" in shown[-1] and "not reviewed again unless you ask" in shown[-1]
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is False, "the author's revision"
    starts = [body for gateway in FakeGateway.instances for body in gateway.start_requests]
    assert len(starts) == 1 and all(body["outputSchema"]["required"] == ["findings"] for body in starts), starts


@pytest.mark.parametrize("denied", [False, True], ids=["absent", "denied"])
def test_a_full_seat_only_reads_the_trust_of_its_tasks_own_result_folder(tmp_path, monkeypatch, fake_route, denied):
    """A result with no workspace change is reviewed in its task's own folder of retained results in the data root
    (``task_results/artifacts/<task>/source_handles/tool_results``). A full seat runs delegated in its own checking
    area, so where the engine's scoped trust answer names its source that folder is only read: with no record the seat
    starts; a denial written since refuses it before any start. No other folder (the data root, the owner's own
    folder) is read or granted."""
    import pathlib

    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    set_review_pool(monkeypatch, pool_roster(pool_seat(
        "independent", "fake-review=fake-small", kind="agent_session", access="full")))
    monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
    trust, init = [], FakeGateway.__init__

    def scoped(root, temporary=False):
        trust.append((root, temporary))
        if denied:
            raise ClaudexorUnavailable("trust_full_access_required", "Full access is disabled", status_code=403)
        return {"allowFullAccess": True}

    def source_naming(self, *args, **kwargs):  # the engine floor whose scoped trust answer names its source
        init(self, *args, **kwargs)
        self.engine_version, self.trust_source_named, self.ensure_full_access = "5.1.0", True, scoped

    monkeypatch.setattr(FakeGateway, "__init__", source_naming)
    result_review_at_delivery(ctx, "FINAL ANSWER: 2", {"tool_calls": []}, [].append)
    results = pathlib.Path(ctx.drive_root, "task_results", "artifacts", ctx.task_id, "source_handles", "tool_results")
    starts = [body for gateway in FakeGateway.instances for body in gateway.start_requests]
    assert trust and set(trust) == {(str(results), True)}, trust
    if denied:
        assert not starts
    else:
        [body] = starts
        assert len(trust) == 1 and body["scope"]["root"] == str(results) and body["access"] == "full"
        assert body["execution"]["delegated"] is True and body["execution"]["workspaceRoot"] != str(results)


def test_required_hands_back_a_seats_failed_preparation_beside_a_pass_once(tmp_path, monkeypatch):
    """#5353: the session seat's start could not prepare its scratch (DELEGATED_ADMISSION §2). The Required handback
    of a PASS names that seat's gap in the receipts' words, once; the received outcome is not handed back again."""
    from ouroboros.helper_receipt import service_gaps
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        actor.raw_text = "[]"
        if slot.slot_id == "t2":  # the golden session seat; an API episode prepares nothing
            actor.usage = {**actor.usage, "review_source_delivery": {"service_gap": "scratch_unavailable"}}
        return actor

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    shown, trace, [said] = [], {"tool_calls": []}, service_gaps("scratch_unavailable")

    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
    assert "PASS" in shown[0] and f"Reviewer seat t2: {said}" in shown[0], shown[0]
    assert shown[0].count("Reviewer seat ") == 1, "only the seat whose start failed its preparation"
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False
    assert len(sends) == 3 and len(shown) == 1


def test_a_handback_of_fresh_outcomes_names_only_the_fresh_seats_preparation_gap():
    """``_outcome_lines`` with ``fresh``: a seat whose outcome the author already received is not named again."""
    from ouroboros.helper_receipt import service_gaps
    from ouroboros.tools.review_result import _findings_text

    rows = review_ledger.build_rows({"triad_raw": [
        {"slot_id": "t1", "route": "api_chat", "status": "responded", "raw_text": "[]"},
        {"slot_id": "t2", "route": "agent_session", "status": "responded", "raw_text": "[]",
         "usage": {"review_source_delivery": {"service_gap": "scratch_unavailable"}}}]})
    record = {"record_id": "r1", "task_id": "t1", "rows": rows, "state": "settled", "dispatch_refusal": None,
              "verdict": {"aggregate": "NOT_DISPATCHED"}}
    line, ctx = f"Reviewer seat t2: {service_gaps('scratch_unavailable')[0]}", SimpleNamespace(task_id="t1")
    assert [seat.get("service_gap") for seat in rows] == [None, "scratch_unavailable"]
    assert _findings_text(ctx, record).count(line) == _findings_text(ctx, record, fresh={"t2"}).count(line) == 1
    assert "Reviewer seat" not in _findings_text(ctx, record, fresh={"t1"})


def test_nothing_is_forced_for_a_child_auto_off_or_a_plain_text_answer(tmp_path, monkeypatch):
    from ouroboros.tools.review_result import result_review_at_delivery

    sends: list[dict] = []
    for kwargs, protocol in (({"root": False}, True), ({"root": False, "mode": "auto"}, True),
                             ({"mode": "auto"}, True), ({"mode": "off"}, True), ({}, False)):
        ctx = _floor_ctx(tmp_path / str(len(sends)) / repr(sorted(kwargs.items())).replace("/", ""), monkeypatch, **kwargs)
        if protocol:
            _produced_answer_protocol(monkeypatch)
        else:
            monkeypatch.setattr("ouroboros.contracts.task_contract.answer_protocol_active", lambda ctx: False)
        monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
        trace = {"tool_calls": []}
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, lambda text: None) is False, kwargs
        assert not trace.get("review_runs")
    assert sends == []


def test_required_reviews_presence_results_without_holding_them_and_ignores_a_declared_expected_output(
        tmp_path, monkeypatch):
    from ouroboros.tools.review_result import required_material, result_review_at_delivery

    sends: list[dict] = []
    ctx = _floor_ctx(tmp_path / "presence", monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    _produced_answer_protocol(monkeypatch)
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    # The host stamps a Presence turn before any review (``presence_runner._build_task``).
    ctx.task_metadata = {**dict(getattr(ctx, "task_metadata", None) or {}), "presence_event_identity": "event-1"}
    trace, shown = {"tool_calls": []}, []
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False, \
        "Presence speech is never held for a review"
    assert shown == [] and len(sends) == 3, "its owed review still runs, with nobody waiting for it"
    [run] = trace["review_runs"]
    presence = review_ledger.load_record(ctx.drive_root, run["record_id"])
    assert presence["panel"]["chosen_by"] == "host" and presence["panel"]["composition"] == "full_pool"
    assert set(presence["panel"]["assigned"]) == {"t1", "t2", "s1"}
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False and len(sends) == 3
    for _ in range(3):  # the same answer reopened by place mail keeps one $0 refusal, without holding speech
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is False
    rows = review_ledger.recent_records(ctx.drive_root, ctx.task_id, limit=50, surface="result")
    refused = [row for row in rows if (row.get("verdict") or {}).get("aggregate") == "NOT_DISPATCHED"]
    assert len(refused) == 1 and len(sends) == 3 and shown == []
    current = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    assert len(current) == 1 and current[0]["record_id"] == refused[0]["record_id"]
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "2")
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is False
    assert len(sends) == 6 and shown == [], "a raised ceiling permits its review; Presence still never holds"
    sends.clear()

    # The expected result a task was given is intent, never production (owner, 11 Oct, #1731).
    ctx = _floor_ctx(tmp_path / "declared", monkeypatch)
    monkeypatch.setattr("ouroboros.contracts.task_contract.answer_protocol_active", lambda ctx: False)
    ctx.task_metadata = {**dict(getattr(ctx, "task_metadata", None) or {}),
                         "task_contract": {"expected_output": "A report with three findings",
                                           "acceptance_criteria": ["three findings"]}}
    answer = "The report lists three findings."
    assert required_material(ctx, {"tool_calls": []}, answer) == ""
    assert result_review_at_delivery(ctx, answer, {"tool_calls": []}, lambda text: None) is False
    assert sends == []


def test_a_mind_reviewed_result_is_bound_at_delivery_in_auto_without_a_second_wave(tmp_path, monkeypatch):
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    answer = "The summary is in summary.md."
    assert run_review_change(ctx, subject="result", answer=answer)["aggregate"] == "PASS"
    trace = {"tool_calls": []}

    assert result_review_at_delivery(ctx, answer, trace, lambda text: None) is True, "no review tool returned it"
    assert result_review_at_delivery(ctx, answer, trace, lambda text: None) is False
    assert len(sends) == 3, "binding never buys a second wave"
    review = _review_axis(trace)
    assert review["status"] == "pass" and review["source"] == "result_review"
    assert _objective_axis(review) == {"status": "pass", "source": "result_review", "review_status": "pass"}


def test_an_advisory_finish_over_findings_is_the_authors_own_decision(tmp_path, monkeypatch):
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    trace = {"tool_calls": []}

    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, lambda text: None) is True
    [run] = trace["review_runs"]
    assert not run.get("informed_finish"), "findings shown, nothing decided yet"
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, lambda text: None) is False
    finish = run["informed_finish"]  # bound to the exact subject delivered and the outcome that reached the author
    assert finish["subject_sha"] == run["binding_hash"] and finish["record_ids"] == [run["record_id"]]
    assert finish["outcomes"] and run["enforcement"] == "advisory"
    review = _review_axis(trace)
    assert (review["status"], review["source"], review.get("author_finish")) == ("fail", "result_review", "author_finish")
    assert _objective_axis(review)["source"] == "author_acceptance" and _objective_axis(review)["status"] == "pass"


def test_money_refusal_keeps_its_recovery_not_the_review_cycle_ceiling(tmp_path, monkeypatch):
    from ouroboros import usage_accounting as ua
    from ouroboros.tools.review_result import result_review_at_delivery
    from ouroboros.usage_admission import work_cap_target

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    monkeypatch.setattr(ua, "_reservation_cost", lambda *_a, **_kw: 1.)
    sends = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    scope = ua.UsageScope(drive_root=str(ctx.drive_root), task_id=ctx.task_id,
                          root_task_id=ctx.task_id, root_limit_usd=1., global_limit_usd=10.)
    trace, shown = {"tool_calls": []}, []
    with ua.usage_scope(scope):
        ua.execute_physical_attempt(ua.AttemptRequest(model="fake", provider="test", reservation_usd=1.),
                                    lambda: {}, extractor=lambda _: ({"prompt_tokens": 1}, 1., True))
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
    assert not sends
    assert trace["review_runs"][0]["dispatch_refusal"] == "review_wave_budget_insufficient"
    said = shown[-1]
    assert "raises the review ceiling" not in said
    # The scope's first attempt bound this root as its own ordinary $1 group (here the ledger's first row, as no task
    # record exists; a started task pins it at admission). A conversational raise amends that cap; the per-task
    # setting applies only to later work (#4267).
    bound = work_cap_target(ctx.drive_root, {}, ctx.task_id)
    assert [bound.get(key) for key in ("error", "billing_group_id", "billing_group_limit_usd")] == [
        None, ctx.task_id, 1.], bound
    assert f"$1.000000 for group {ctx.task_id}" in said
    assert "this work's cap" in said and "set_task_cost_cap" in said
    assert "per-task setting does not amend" in said
    assert "raise the per-task budget" not in said and "raise TOTAL_BUDGET" not in said
    assert "retry this review" in said and 'review_change(subject="result")' in said
    assert "commit-gate" not in said and "same commit" not in said
    assert "was reviewed before delivery" not in said


def test_an_advisory_delivery_after_a_shown_refusal_is_the_authors_own_decision(tmp_path, monkeypatch):
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    trace, shown = {"tool_calls": []}, []

    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True  # findings first
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is True  # refused, shown once
    assert "You decide" in shown[-1]
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is False, "the mind decided"
    current = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    assert [run["informed_finish"]["subject_sha"] for run in current] == [current[0]["binding_hash"]]
    assert len(sends) == 3 and _objective_axis(_review_axis(trace))["source"] == "author_acceptance"


@pytest.mark.parametrize(("checkpointed", "owner_message"), [(False, False), (True, True)])
def test_delivery_collects_the_running_review_the_mind_started_without_buying_another(tmp_path, monkeypatch,
                                                                                      owner_message, checkpointed):
    """With ``owner_message`` an owner message arrives while the review runs (the usual reason its author left
    it): the running review of the same answer is still collected at $0 under its own subject, and since it
    judged the earlier request the host asks once whether the new words change it; delivering again keeps it."""
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    for mode in ("auto", "required"):
        ctx = _floor_ctx(tmp_path / mode, monkeypatch, mode=mode)
        _produced_answer_protocol(monkeypatch)
        sends: list[dict] = []
        answer, starts = _pending_then_answering_seat("t2", f"invocation-t2-{mode}")
        monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
        first = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 2", goal="Check the arithmetic",
                                  author_questions=["Is 2 the answer?"])
        assert first["state"] == "pending" and len(sends) == 3, (mode, first)
        if owner_message:
            ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []),
                                     {"source": "owner_mailbox", "content": "How far along are you?", "msg_id": "m-2"}]

        trace, shown = {"tool_calls": []}, []
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True, mode
        if owner_message:  # one question, which carries the collected outcome too
            assert "How far along are you?" in shown[0] and "deliver again" in shown[0], shown
        assert "(record " in shown[0] and "PASS" in shown[0], "the collected outcome reaches the mind first"
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False, mode
        assert len(sends) == 4 and sends[3]["slot_id"] == "t2" and sends[3]["reconcile_only"] is True, \
            "the delivery rejoined the running wave's own seat; no second wave was bought"
        [run] = trace["review_runs"]
        assert (run["record_id"], run["aggregate_signal"]) == (first["record_id"], "PASS"), mode
        record = review_ledger.load_record(ctx.drive_root, first["record_id"])
        assert record["brief"]["goal"] == "Check the arithmetic", "the collected record keeps the mind's brief"
        from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark
        from ouroboros.late_review_marks import replay_owed_late_reviews
        from ouroboros.task_results import write_task_result
        from ouroboros.working_checkpoint import flush_content_acks

        assert not (record.get("waiting") or {}).get("seen_outcome_states"), "showing alone is not a saved receipt"
        if checkpointed:
            flush_content_acks(ctx)  # the successful transcript checkpoint's commit point
        write_task_result(ctx.drive_root, ctx.task_id, "completed", chat_id=1)
        assert replay_owed_late_reviews(ctx.drive_root)["settled"] == 1
        marks = [mark for mark in ChronicleStore(ctx.drive_root).active_marks(None) if is_late_review_mark(mark)]
        assert bool(marks) is (not checkpointed), "only a whole saved host handback makes the unwaited mark redundant"


def test_an_earlier_answers_pass_stands_beside_the_delivered_one_as_that_versions(tmp_path, monkeypatch):
    """Advisory, 1=B (16 Sep 2026): the PASS of A, received, accompanies the revised B's delivery as an earlier
    version's PASS; it never becomes a review of B's bytes and buys nothing."""
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    assert run_review_change(ctx, subject="result", answer="Report A")["aggregate"] == "PASS"
    trace = {"tool_calls": []}
    assert result_review_at_delivery(ctx, "Report A", trace, lambda text: None) is True  # handed back once
    assert result_review_at_delivery(ctx, "Report A", trace, lambda text: None) is False
    reviewed = trace["review_runs"][0]["binding_hash"]
    assert result_review_at_delivery(ctx, "Report B", trace, lambda text: None) is False and len(sends) == 3
    [run] = trace["review_runs"]
    assert run["earlier_revision"] is True and run["reviewed_subject_sha"] == reviewed != run["binding_hash"]
    review = _review_axis(trace)
    assert (review["status"], review["author_finish"]) == ("pass", "previous_revision_accepted")
    assert _objective_axis(review) == {"status": "pass", "source": "author_acceptance", "review_status": "pass",
                                       "reason": "previous_revision_accepted"}


def test_pending_review_finish_delivers_over_a_running_review(tmp_path, monkeypatch):
    import ouroboros.tools.review_change as review_change_mod
    from ouroboros.tools.review_result import pending_review_choice_offered, result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    monkeypatch.setattr(review_change_mod, "run_review_change",
                        lambda ctx, **kwargs: {"state": "pending", "record_id": "rl-running"})
    shown = []
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", {"tool_calls": []}, shown.append) is True
    assert pending_review_choice_offered(ctx) is True
    assert "pending_review=finish" in shown[0]
    ctx._acceptance_pending_review_choice = "finish"
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", {"tool_calls": []}, shown.append) is False


@pytest.mark.parametrize("runtime", ["pro", "cyber_pro"])
def test_a_running_review_the_mind_started_is_waited_for_unless_it_chose_to_finish(tmp_path, monkeypatch, runtime):
    """Collect the one running review under the subject its reviewers hold, even if the answer has changed.
    An explicit finish delivers beside it without buying another review."""
    import hashlib
    import pathlib

    import ouroboros.tools.review_result as review_result
    from ouroboros.body_candidate import serving_repo_dir_for

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", runtime)
    answer = "The summary is in summary.md."
    subject = review_result.result_subject(ctx, SimpleNamespace(answer=""),
                                           governance_root=pathlib.Path(serving_repo_dir_for(ctx)), answer=answer)
    rows = [{"record_id": "rl-mind", "state": "pending", "subject": {"diff_sha": subject.diff_sha}}]
    monkeypatch.setattr(review_result, "_result_rows", lambda ctx: rows)
    collected = []
    monkeypatch.setattr(review_result, "_collect_running",
                        lambda ctx, content, record_id, subject: collected.append((record_id, subject.diff_sha)) or {
                            "state": "pending", "record_id": record_id})
    monkeypatch.setattr("ouroboros.tools.review_change.run_review_change", _never_requested)
    shown = []

    assert review_result.result_review_at_delivery(ctx, answer, {"tool_calls": []}, shown.append) is True, \
        "the default is to wait for the review the mind started (in Cyber Pro too)"
    assert collected == [("rl-mind", subject.diff_sha)] and "still running" in shown[0]
    ctx._acceptance_pending_review_choice = "finish"
    assert review_result.result_review_at_delivery(ctx, answer, {"tool_calls": []}, shown.append) is False, \
        "an explicit finish is honoured"

    earlier = review_result._SUBJECT_HEAD + "The request, then the earlier answer."
    earlier_sha, trace = hashlib.sha256(earlier.encode("utf-8")).hexdigest(), {"tool_calls": []}
    monkeypatch.setattr(review_result, "_retained_subject_text",
                        lambda _ctx, digest: earlier if digest == earlier_sha else "")
    rows[0]["subject"] = {"diff_sha": earlier_sha, "tree_sha": "the-earlier-answer"}
    ctx._acceptance_pending_review_choice = "wait"
    assert review_result.result_review_at_delivery(ctx, answer, trace, shown.append) is True, \
        "the running review of an earlier answer is the one awaited"
    assert collected[1:] == [("rl-mind", earlier_sha)] and len(shown) == 2 and "still running" in shown[1]
    ctx._acceptance_pending_review_choice = "finish"
    assert review_result.result_review_at_delivery(ctx, answer, trace, shown.append) is False and len(shown) == 2
    [run] = trace["review_runs"]
    assert (run["record_id"], run["pending_finish"], run["earlier_revision"]) == ("rl-mind", True, True), run
    assert run["reviewed_subject_sha"] == earlier_sha and run["binding_hash"] == subject.diff_sha, run


# --- Transitions found by the second review round -----------------------------------------------

def _sibling_spent_allowance(tmp_path, monkeypatch):
    """Two children of one root under Auto with one paid result review in the tree: the first child's PASS spends
    it, so the second child's own call is refused at $0 (``review_change._refuse_exhausted``). The returned trace holds
    that call as the loop records it, with the receipt the tool itself published."""
    from ouroboros.tools.review_change import _handle_review_change

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto", root=False)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    ctx.task_id = "first-child"
    assert run_review_change(ctx, subject="result", answer="The first child's answer.")["aggregate"] == "PASS"
    ctx.task_id = "second-child"
    trace = {"tool_calls": []}
    refused, meta = _traced(ctx, trace, "review_change", _handle_review_change, subject="result", answer=ANSWER_2,
                            goal="Check the second child's count")
    assert refused["aggregate"] == "NOT_DISPATCHED" and refused["dispatch_refusal"]["cap"] == 1
    receipt = meta["review_delivery"]
    assert (receipt["record_id"], receipt["outcome_states"], receipt["verdict"]) == (
        refused["record_id"], [], "NOT_DISPATCHED"), receipt
    return ctx, sends, trace


ANSWER_2 = "The second child counted 2."
REVISED_2 = "The second child counted 2 apples."


@pytest.mark.parametrize("case", ["new_task", "advisory"])
def test_a_revision_keeps_the_review_chosen_for_its_result_after_a_refusal_as_after_a_fail(tmp_path, monkeypatch, case):
    """Root, 9 Nov 2026 (owner Q3, Auto chooses): revising the same requested result after its chosen review was
    refused does not erase that choice, as revising after a FAIL does not (``_other_version``): the received refusal
    leaves the revision to its author's reasoned finish, beside the refusal (Done with warnings), with no wave.
    Control: another task of the same root (a new request, its own ownership) that chose no review is not held by
    this one's refusal."""
    from ouroboros.outcomes import _review_axis
    from ouroboros.tools.review_result import result_review_at_delivery

    (ctx, sends, trace), shown = _sibling_spent_allowance(tmp_path, monkeypatch), []
    if case == "new_task":
        ctx.task_id = "third-child"
        assert result_review_at_delivery(ctx, REVISED_2, {"tool_calls": []}, shown.append) is False and shown == []
        assert len(sends) == 3
        return
    ctx._completion_selected = {"action": "finish", "answer": REVISED_2, "rationale": "Named the unit; the count stands."}
    assert result_review_at_delivery(ctx, REVISED_2, trace, shown.append) is False and shown == [] and len(sends) == 3
    [run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    assert run["aggregate"] == "NOT_DISPATCHED" and run["earlier_revision"] is True and run["informed_finish"]
    assert _review_axis(trace)["author_finish"] == "author_finish"


@pytest.mark.parametrize("returned", [True, False])
def test_an_advisory_author_delivers_beside_its_chosen_reviews_refusal(tmp_path, monkeypatch, returned):
    """The same refusal under Advisory is evidence, never a hold or a wave: the review tool's whole return of it is its
    author's receipt, so delivery is at once its informed decision (``returned``); one it never received is shown
    once first. Either way the result is Done with warnings beside the refusal, the chosen review that never ran."""
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.tools.review_result import result_review_at_delivery

    (ctx, sends, trace), shown = _sibling_spent_allowance(tmp_path, monkeypatch), []
    if not returned:
        trace = {"tool_calls": []}  # that call's return never reached its author
        assert result_review_at_delivery(ctx, ANSWER_2, trace, shown.append) is True and "NOT_DISPATCHED" in shown[0]
    assert result_review_at_delivery(ctx, ANSWER_2, trace, shown.append) is False
    assert len(shown) == (0 if returned else 1) and len(sends) == 3
    review = _review_axis(trace)
    assert review["status"] == "degraded" and review["author_finish"] == "author_finish" and "blocked_reason" not in review
    axes = {"execution": {"status": "ok"}, "review": review, "objective": _objective_axis(review)}
    assert outcome_phase({"status": "completed", "outcome_axes": axes}, {}) == "warn"


@pytest.mark.parametrize("change", ["owner_requirement", "late_artifact"])
def test_collecting_a_running_review_keeps_the_subject_its_seats_saw(tmp_path, monkeypatch, change):
    """The delivery step collects the record it selected with the subject it froze: material that changes
    between the lookup and the collection never rewrites that record's identity or inherits its verdict."""
    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    answer, _starts = _pending_then_answering_seat("t2", f"identity-{change}")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam([], answer=answer))
    first = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 2", goal="Check the arithmetic")
    assert first["state"] == "pending"
    identity = ("kind", "root", "diff_sha", "tree_sha")  # the subject itself; its retention note settles later
    original = {k: review_ledger.load_record(review_ledger.ledger_root(ctx), first["record_id"])["subject"][k]
                for k in identity}
    collect, ask = rr._collect_running, rr._ask

    def change_then_collect(ctx, content, record_id, subject):
        if change == "late_artifact":
            store_task_artifact_bytes(ctx.drive_root, ctx.task_id, "late-result.txt", b"additional produced output")
        else:
            monkeypatch.setattr(rr, "_ask", lambda c: ask(c) + "\nNew owner requirement: answer must be 3.")
        return collect(ctx, content, record_id, subject)

    monkeypatch.setattr(rr, "_collect_running", change_then_collect)
    rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", {"tool_calls": []}, lambda _: None)
    after = review_ledger.load_record(review_ledger.ledger_root(ctx), first["record_id"])["subject"]
    assert {k: after[k] for k in identity} == original


def test_a_review_that_settled_between_the_lookup_and_the_collection_still_holds_its_fail(tmp_path, monkeypatch):
    """The round settles FAIL after the delivery step saw it pending, so the collection finds no open
    operation; the step reads the record again and shows its findings first instead of delivering."""
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    pending, _starts = _pending_then_answering_seat("t2", "settlement-race")

    def answer(request, slot, actor, **kwargs):
        actor.raw_text = CRITICAL if slot.slot_id == "t1" else "[]"
        return pending(request, slot, actor, **kwargs)

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    args = dict(subject="result", answer="FINAL ANSWER: 2", goal="Check the arithmetic")
    assert run_review_change(ctx, **args)["state"] == "pending"
    collect, settled_at = rr._collect_running, []

    def settle_then_collect(ctx, content, record_id, subject):
        assert run_review_change(ctx, **args)["aggregate"] == "FAIL"  # the paid round settles first
        settled_at.append(len(sends))
        return collect(ctx, content, record_id, subject)

    monkeypatch.setattr(rr, "_collect_running", settle_then_collect)
    shown: list[str] = []
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", {"tool_calls": []}, shown.append) is True
    assert "FAIL" in shown[0] and len(sends) == settled_at[0], "the settled FAIL is shown; nothing new is bought"


@pytest.mark.parametrize("foreign", [False, True])
def test_an_unknown_or_foreign_round_is_never_collected_or_bought(tmp_path, monkeypatch, foreign):
    import copy

    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    sends: list[dict] = []
    answer, _starts = _pending_then_answering_seat("t2", "foreign-round")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    first = run_review_change(ctx, subject="result", answer="Answer A")
    key = review_ledger.load_record(review_ledger.ledger_root(ctx), first["record_id"])["fingerprints"]["retry_key"]
    if foreign:
        ctx = copy.copy(ctx)
        ctx.task_id = "other-task"
    else:
        key = "no-such-round"
    before = len(sends)
    with pytest.raises(ReviewChangeArgumentError):
        run_review_change(ctx, subject="result", answer="Answer A", _rejoin_retry_key=key)
    assert len(sends) == before


def test_returning_to_an_exactly_reviewed_answer_makes_its_review_current_again(tmp_path, monkeypatch):
    """A -> B -> A with unchanged material: A's own settled PASS is bound again and counts (it was only
    superseded while B was the answer); it is never revived for changed material."""
    from ouroboros.outcomes import _review_axis
    from ouroboros.tools import review_result as rr

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam([]))
    run_review_change(ctx, subject="result", answer="Reviewed answer A")
    trace = {"tool_calls": [], "delivery_candidate": {"acceptance_binding": {"authoritative": False}}}
    assert rr.result_review_at_delivery(ctx, "Reviewed answer A", trace, lambda _: None)  # handed back once
    assert not rr.result_review_at_delivery(ctx, "Reviewed answer A", trace, lambda _: None)
    rr.supersede_result_runs(trace, "candidate-2")  # a new candidate (B) replaced it
    assert not rr.result_review_at_delivery(ctx, "Different answer B", trace, lambda _: None)
    assert not rr.result_review_at_delivery(ctx, "Reviewed answer A", trace, lambda _: None)
    assert not trace["review_runs"][0].get("superseded_by_revision")
    assert _review_axis(trace)["status"] == "pass"


def test_the_same_unchanged_result_call_collects_its_running_review_after_an_owner_message(tmp_path, monkeypatch):
    """The settlement notice promises that re-issuing the same unchanged call collects the left review at $0: an
    owner message in between does not make the running review of the same answer unreachable. Once collected, the
    same call reviews the current request, with the new words in its subject."""
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    sends: list[dict] = []
    answer, _starts = _pending_then_answering_seat("t2", "invocation-same-call")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    args = dict(subject="result", answer="The report lists three findings.", goal="Check the report")
    first = run_review_change(ctx, **args)
    assert first["state"] == "pending" and len(sends) == 3
    ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []),
                             {"source": "owner_mailbox", "content": "Also mention the backup window.", "msg_id": "m-2"}]
    again = run_review_change(ctx, **args)
    assert again["record_id"] == first["record_id"] and again["state"] == "settled" and len(sends) == 4
    # Once collected, the same call reviews the current request: the new words are in its subject.
    current = run_review_change(ctx, **args)
    assert current["record_id"] != first["record_id"] and len(sends) == 7
    record = review_ledger.load_record(review_ledger.ledger_root(ctx), current["record_id"])
    assert record["subject"]["tree_sha"] == review_ledger.load_record(
        review_ledger.ledger_root(ctx), first["record_id"])["subject"]["tree_sha"], "the same answer"
    assert "Also mention the backup window." in rr.result_subject(
        ctx, SimpleNamespace(answer=args["answer"]), governance_root=ctx.repo_dir).diff_text


def test_collecting_a_rebuttal_bearing_review_keeps_its_provenance_and_its_reuse(tmp_path, monkeypatch):
    """The host collects the mind's running review under that dispatch's own provenance (its brief and its
    fingerprints, the reuse key over the rebuttal its seats read), so the mind's identical call afterwards is
    reused at $0, never bought again."""
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    sends: list[dict] = []
    answer, _starts = _pending_then_answering_seat("t2", "invocation-rebuttal")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    args = dict(subject="result", answer="The sum is 12.", goal="Check the sum",
                review_rebuttal="I re-added the column by hand; it is 12, not 11.")
    first = run_review_change(ctx, **args)
    assert first["state"] == "pending"
    root = review_ledger.ledger_root(ctx)
    pending = review_ledger.load_record(root, first["record_id"])
    assert result_review_at_delivery(ctx, "The sum is 12.", {"tool_calls": []}, lambda _: None) is True  # collected
    settled = review_ledger.load_record(root, first["record_id"])
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
    assert settled["fingerprints"] == pending["fingerprints"] and settled["brief"] == pending["brief"]
    paid = len(sends)
    again = run_review_change(ctx, **args)
    assert again["reused"] is True and again["record_id"] == first["record_id"] and len(sends) == paid


def test_a_lost_rejoin_shows_the_recorded_outcomes_and_an_explicit_finish_keeps_that_review_pending(tmp_path, monkeypatch):
    """A failed collection lookup proves neither death nor non-dispatch. Show the already recorded findings;
    an explicit finish binds this same unresolved review without sending another request, its acceptance naming the
    outcomes it was shown, never the bare record id over them, and the card saying it finished before the verdict."""
    from ouroboros.helper_receipt import service_gaps
    from ouroboros.outcomes import _review_axis
    from ouroboros.tools import review_change_custody as custody
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    pending, _starts = _pending_then_answering_seat("t2", "lost-operation")

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        actor.raw_text = CRITICAL if slot.slot_id == "t1" else "[]"
        actor = pending(request, slot, actor, retry_state=retry_state,
                        pending_invocation_checkpoint=pending_invocation_checkpoint)
        if slot.slot_id == "t2" and retry_state.get("pending_invocation_id") != "lost-operation":
            actor.usage = {**actor.usage, "review_source_delivery": {"service_gap": "scratch_unavailable"}}
        return actor

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    first = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 2")
    assert first["state"] == "pending" and len(sends) == 3
    root, record_id = review_ledger.ledger_root(ctx), first["record_id"]
    original = review_ledger.load_record(root, record_id)
    [open_seat] = [row for row in original["rows"] if review_ledger.seat_open(row)]
    assert (open_seat["seat_id"], open_seat["service_gap"]) == ("t2", "scratch_unavailable")
    lost, lookup = original["fingerprints"]["retry_key"], custody.pending_round_attempt
    # Only the collection lookup stops finding this operation; no death or non-dispatch is established.
    monkeypatch.setattr(custody, "pending_round_attempt",
                        lambda ctx, **kw: None if kw.get("retry_key") == lost else lookup(ctx, **kw))
    answer_text, rationale = "FINAL ANSWER: 2", "Deliver now with the remaining review outcome unknown."
    trace, shown, before = {"tool_calls": []}, [], len(sends)
    assert rr.result_review_at_delivery(ctx, answer_text, trace, shown.append) is True
    [notice] = shown
    assert record_id in notice and "Could not rejoin collection" in notice and "pending_review=finish" in notice
    assert "Unconfirmed reviewer outcomes remain unknown" in notice and "still running" not in notice
    assert '"seat_id": "t1"' in notice and "missing_section" in notice
    assert '"seat_id": "s1"' in notice and '"seat_id": "t2"' not in notice
    [warning] = service_gaps("scratch_unavailable")
    assert notice.count(f"Reviewer seat t2: {warning}") == 1
    assert len(sends) == before and not trace.get("review_runs")
    assert trace["review_decision"]["trigger"] != "not_dispatched"

    ctx._acceptance_pending_review_choice = "finish"
    ctx._completion_selected = {"action": "finish", "answer": answer_text, "pending_review": "finish",
                                "rationale": rationale}
    assert rr.result_review_at_delivery(ctx, answer_text, trace, shown.append) is False
    assert len(shown) == 1 and len(sends) == before
    [run] = trace["review_runs"]
    assert (run["record_id"], run["binding_hash"], run["pending_finish"], run["aggregate_signal"]) == (
        record_id, original["subject"]["diff_sha"], True, "")
    assert run["informed_finish"]["rationale"] == rationale
    still = review_ledger.load_record(root, record_id)
    assert run["informed_finish"]["outcomes"] == sorted(rr._outcome_keys(still)) != [record_id], run["informed_finish"]
    review = _review_axis(trace)
    assert (review["status"], review["author_finish"], review["pending_review"]["record_id"]) == (
        "awaiting", "author_finish_pending", record_id)
    assert review["author_finish_over"] == {"kind": "before_verdict", "verdict": ""}, review
    assert still["state"] == "pending"


def test_a_late_settlement_just_before_the_rejoin_write_keeps_the_rounds_provenance(tmp_path, monkeypatch):
    """The left-review collector may settle the record an instant before the host's collection writes it: the
    rejoin still keeps the round's brief and fingerprints, so the mind's identical call is reused at $0."""
    from ouroboros.review_pause import _settle_left_record
    from ouroboros.tools import review_change as rc
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "5")
    sends: list[dict] = []
    answer, _starts = _pending_then_answering_seat("t2", "write-race")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    args = dict(subject="result", answer="The sum is 12.", goal="Check the sum", review_rebuttal="It is 12, not 11.")
    first = rc.run_review_change(ctx, **args)
    assert first["state"] == "pending"
    root = review_ledger.ledger_root(ctx)
    original = review_ledger.load_record(root, first["record_id"])
    write = rc._write

    def late_settle_then_write(drive, record, *, rejoin=False):
        if rejoin:
            seats = [{"slot_id": row["seat_id"], "model": row["requested"]["model"], "parts": ["result"],
                      "raw_text": "[]", "status": "completed", "operation_state": "settled"} for row in original["rows"]]
            settled = _settle_left_record({"record_id": record.record_id, "drive_root": drive}, seats, final=False)
            assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
        return write(drive, record, rejoin=rejoin)

    monkeypatch.setattr(rc, "_write", late_settle_then_write)
    assert result_review_at_delivery(ctx, args["answer"], {"tool_calls": []}, lambda _: None) is True  # collected
    assert review_ledger.load_record(root, first["record_id"])["fingerprints"] == original["fingerprints"]
    assert rc.run_review_change(ctx, **args)["reused"] is True



@pytest.mark.parametrize("words_change_the_request", [True, False])
def test_new_owner_words_after_a_review_of_the_same_answer_are_asked_about_once(tmp_path, monkeypatch,
                                                                                words_change_the_request):
    """Owner, 18.10 (A): the only review of this exact answer judged an earlier request, so the host shows the
    owner's words since then once and asks. If they change what was asked, the mind asks for a review of the
    current request (the reviewers now see them and FAIL it; the FAIL is shown first); if not, it delivers again and
    the earlier review stands, with no new seat.

    The question names each new row by its identity — the reference token of its stamp, whole — never by likeness
    of words or of the whole stamp: a one-word row and a Project room's row are named with their stamps; ``msg m-1``
    is not ``msg m-12`` (the earlier subject holds the longer token, which a substring match would read as the
    shorter); a row whose source or date merely changed, or that the earlier subject held under its pre-update
    ``msg`` reference, is not named; a subject that cannot be read back names every row; none of it buys a seat."""
    from ouroboros import dialogue_store as ds
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.tools import review_result as rr

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    room = create_project(ctx.drive_root, "quotas", name="Quotas")["chat_id"]
    bind_task_to_project(ctx.drive_root, ctx.task_id, "quotas", room, origin={"absent": "system"})
    ctx._owner_directives = [{"source": "owner_mailbox", "content": "да", "msg_id": "m-12", "received": "2026-10-01T00:00:00+00:00"},
                             {"source": "owner_mailbox", "content": "Use miles", "msg_id": "m-3", "client_message_id": "cm-3"}]
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    trace, shown = {"tool_calls": []}, []
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 12 miles", trace, shown.append) is True, "its PASS first"
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 12 miles", trace, shown.append) is False, "then delivers"
    paid = len(sends)
    words = "Requirement change: give the distance in kilometres."
    # Since that review: the first «да» rides on under another source and date (a Continue's corpus); the pre-update
    # row is now held with its chat row (one identity, two printed references); a second «да» (``msg m-1``, inside
    # the seen ``msg m-12`` as a substring), the change, and a «да» in the Project room are new.
    ctx._owner_directives = [{"source": "owner_corpus", "content": "да", "msg_id": "m-12", "ts": "2026-10-01T00:00:01+00:00"},
                             ctx._owner_directives[1], {"source": "owner_mailbox", "mail_kind": "owner_text", "content": "да", "msg_id": "m-1"},
                             {"source": "owner_mailbox", "mail_kind": "owner_text", "content": words, "msg_id": "m-2"}]
    ctx._held_owner_messages = {"row:held": {"ts": "2026-10-01T00:00:02+00:00", "direction": "in", "chat_id": 1,
                                             "text": "Use miles", "client_message_id": "cm-3", "task_id": ""}}
    ds.append(ctx.drive_root, "chat", {"ts": "2026-10-01T00:00:03+00:00", "direction": "in", "chat_id": room, "text": "да",
                                       "client_message_id": "cm-room", "task_id": ""})
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 12 miles", trace, shown.append) is True, "asked once"
    assert words in shown[-1] and len(sends) == paid
    assert [line for line in shown[-1].split("\n") if line.startswith("- [")] == [
        f"- [owner · owner_mailbox of task {ctx.task_id} · msg m-1]", f"- [owner · owner_mailbox of task {ctx.task_id} · msg m-2]",
        f"- [2026-10-01T00:00:03+00:00 · owner · room_message · chat {room} / cm-room]"]
    assert "msg m-12]" not in shown[-1] and "cm-3" not in shown[-1] and "Use miles" not in shown[-1]
    # A retained subject that cannot be read back names every current row, and buys nothing.
    every = rr._request_changed_text(ctx, {"record_id": "lost", "subject": {"diff_sha": "0" * 64}, "verdict": {"aggregate": "PASS"}})
    assert every.count("\n- [") == 5 and "msg m-12]" in every and "chat 1 / cm-3]" in every and len(sends) == paid
    if words_change_the_request:
        monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
        current = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 12 miles")
        assert current["aggregate"] == "FAIL" and len(sends) == paid + 3
        reviewed = review_ledger.load_record(review_ledger.ledger_root(ctx), current["record_id"])["subject"]["diff_sha"]
        assert words in rr._retained_subject_text(ctx, reviewed), "the reviewers saw the new words"
        assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 12 miles", trace, shown.append) is True
        assert "FAIL" in shown[-1], "the review of the current request is shown first"
    else:
        assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 12 miles", trace, shown.append) is False
        current = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
        assert [(run["aggregate_signal"], run.get("earlier_request")) for run in current] == [("PASS", True)]
        assert len(sends) == paid, "the earlier review stands; nothing new is bought"


def test_another_call_of_the_same_answer_reviews_the_current_request_not_the_running_one(tmp_path, monkeypatch):
    """Only the same unchanged call collects the running review of an earlier request: a call with another brief
    (here another goal) reviews the request as it is now, never the earlier subject, and leaves that record alone."""
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    sends: list[dict] = []
    answer, _starts = _pending_then_answering_seat("t2", "other-brief")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    first = run_review_change(ctx, subject="result", answer="The sum is 12.", goal="Check the sum")
    assert first["state"] == "pending"
    root = review_ledger.ledger_root(ctx)
    before = review_ledger.load_record(root, first["record_id"])
    words = "Also show the working."
    ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []),
                             {"source": "owner_mailbox", "content": words, "msg_id": "m-2"}]
    other = run_review_change(ctx, subject="result", answer="The sum is 12.", goal="Check the working too")
    assert other["record_id"] != first["record_id"]
    reviewed = review_ledger.load_record(root, other["record_id"])["subject"]["diff_sha"]
    assert words in rr._retained_subject_text(ctx, reviewed), "the current request was reviewed"
    assert review_ledger.load_record(root, first["record_id"])["subject"] == before["subject"]


def _floor_review(tmp_path, monkeypatch, answers=None):
    """The Required root of the tests above over the golden seats: ``(ctx, sends, trace, shown)``."""
    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, answers))
    return ctx, sends, {"tool_calls": []}, []


@pytest.mark.parametrize("writer", ["working", "owner_wait"])
def test_findings_shown_before_a_cold_continuation_are_not_shown_again(tmp_path, monkeypatch, writer):
    """Advisory: findings shown, the process ends; the same task continued from either saved source delivers on
    the mind's decision instead of holding for the same findings again."""
    from ouroboros.tools import review_result as rr
    from tests.test_working_checkpoint import cold_continuation

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch, answers={"t1": CRITICAL})
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True, "findings first"
    before = ctx._result_review_shown = [f"review:{'0' * 32}#FAIL", *ctx._result_review_shown]  # #2339's token form
    ctx, trace = cold_continuation(ctx, trace, monkeypatch, writer=writer)
    assert ctx._result_review_shown == before, "a token beside a record id, value for value and in order"
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False, "the mind decided"
    [run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    assert run["informed_finish"]["subject_sha"] == run["binding_hash"]
    assert len(shown) == 1 and len(sends) == 3, "shown once, reviewed once"


def test_a_changed_request_is_asked_about_once_per_subject_across_a_cold_continuation(tmp_path, monkeypatch):
    """The ask binds (review, subject): that pair is not asked again after the process ended, while newer owner
    words over the SAME answer form a new subject that is asked about once more."""
    from ouroboros.tools import review_result as rr
    from tests.test_working_checkpoint import cold_continuation

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch)
    answer = "FINAL ANSWER: 12 miles"
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True, "unreceived PASS is shown"
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False, "the mind decided"
    ctx._owner_directives = [{"source": "owner_mailbox", "content": "Also mention the route.", "msg_id": "m-2"}]
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True, "asked once"
    ctx, trace = cold_continuation(ctx, trace, monkeypatch, writer="owner_wait")
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False, "the same pair is not asked again"
    ctx._owner_directives.append({"source": "owner_mailbox", "content": "And name the start town.", "msg_id": "m-3"})
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True, "a new subject is asked about"
    assert "And name the start town." in shown[-1] and len(shown) == 3 and len(sends) == 3


def test_a_shown_refusal_stands_across_a_cold_continuation(tmp_path, monkeypatch):
    """A shown $0 refusal outlives the process: the mind's informed decision delivers, writing no new refusal."""
    from ouroboros.tools import review_result as rr
    from tests.test_working_checkpoint import cold_continuation

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch, answers={"t1": CRITICAL})
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True  # FAIL shown
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is True  # refused, shown

    root, task_id = review_ledger.ledger_root(ctx), ctx.task_id
    written = len(review_ledger.recent_records(root, task_id, limit=50, surface="result"))
    ctx, trace = cold_continuation(ctx, trace, monkeypatch)
    delivered = rr.result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append)
    assert len(review_ledger.recent_records(root, task_id, limit=50, surface="result")) == written, "no new refusal"
    assert delivered is False and len(shown) == 2, "the mind decided"


@pytest.mark.parametrize("new_id, legacy", [(True, False), (False, True)])
def test_no_presentation_is_invented_for_a_new_execution_or_a_legacy_source(tmp_path, monkeypatch, new_id, legacy):
    """A new execution id borrows no review state and an older source cannot say what was shown: both start with
    nothing shown (nor a running review), so a legacy source's findings show once more, never reviewed again."""
    from ouroboros.tools import review_result as rr
    from tests.test_working_checkpoint import cold_continuation

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch, answers={"t1": CRITICAL})
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
    if legacy:  # a source that old holds no receipt of the handback in its trace either (``rr.RECEIVED``)
        assert trace.pop(rr.RECEIVED)
    fresh, restored = cold_continuation(ctx, trace, monkeypatch, new_id=new_id, legacy=legacy)
    assert ctx._result_review_shown and fresh._result_review_pending == ""
    assert not (fresh._result_review_shown or fresh._result_review_request_asked or fresh._result_review_refused)
    if legacy:
        assert rr.result_review_at_delivery(fresh, "FINAL ANSWER: 2", restored, shown.append) is True
        assert len(shown) == 2 and len(sends) == 3


def test_the_host_floor_seats_the_whole_pool_and_records_that_the_host_chose(tmp_path, monkeypatch):
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    trace = {"tool_calls": []}

    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, lambda _text: None) is True  # its PASS, first
    assert len(sends) == 3
    [run] = trace["review_runs"]
    record = review_ledger.load_record(ctx.drive_root, run["record_id"])
    assert record["panel"]["chosen_by"] == "host" and record["panel"]["composition"] == "full_pool"
    assert set(record["panel"]["assigned"]) == {"t1", "t2", "s1"} and "widened_from" not in record["panel"]
    assert ledger_record_panel(record)["panel_facts"]["chosen_by"] == "host"


def test_a_minds_review_of_a_required_root_stays_chosen_by_ouroboros(tmp_path, monkeypatch):
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    answer = "FINAL ANSWER: 2"

    first = run_review_change(ctx, subject="result", answer=answer)
    assert first["panel"]["chosen_by"] == "ouroboros" and set(first["panel"]["assigned"]) == {"t1", "t2", "s1"}
    assert result_review_at_delivery(ctx, answer, {"tool_calls": []}, lambda _text: None) is True  # unread: shown
    assert len(sends) == 3, "a review the mind already ran is not bought again as the host's"


def test_required_refuses_an_unexplained_subset_and_composes_a_reason(tmp_path, monkeypatch):
    ctx = _floor_ctx(tmp_path, monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))

    with pytest.raises(ReviewChangeArgumentError, match="REVIEW_PANEL_REASON_REQUIRED"):
        run_review_change(ctx, subject="result", answer="Two findings.", reviewers=["t1"])
    assert sends == []
    composed = run_review_change(ctx, subject="result", answer="Two findings, with a reason.",
                                 reviewers=["t1"], reason="the risky claim")
    assert composed["panel"]["assigned"] == ["t1"] and composed["panel"]["chosen_by"] == "ouroboros"
    assert "widened_from" not in composed["panel"] and [send["slot_id"] for send in sends] == ["t1"]


def test_auto_and_a_child_compose_a_named_subset_without_a_reason(tmp_path, monkeypatch):
    auto = _floor_ctx(tmp_path / "auto", monkeypatch, mode="auto")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    named = run_review_change(auto, subject="result", answer="Auto keeps the named row.", reviewers=["t1"])
    assert named["panel"]["assigned"] == ["t1"] and named["panel"]["composition"] == "composed"

    child = _floor_ctx(tmp_path / "child", monkeypatch, root=False)
    kept = run_review_change(child, subject="result", answer="A child keeps the named row.", reviewers=["t1"])
    assert kept["panel"]["assigned"] == ["t1"] and kept["panel"]["composition"] == "composed"
    assert sorted(send["slot_id"] for send in sends) == ["t1", "t1"]


# --- Owner choices of 8 Nov 2026: production, exact material, the author's decision, enforcement ---------------

def _baselined(ctx):
    """The host's own root-start capture (``agent._capture_mutation_baseline`` -> ``capture_root_baseline``)."""
    from ouroboros.mutation_attribution import capture_root_baseline

    return capture_root_baseline(ctx.drive_root, {"id": ctx.task_id}, system_repo=ctx.repo_dir,
                                 workspace=ctx.active_repo_dir(), conversation=False)


def _write(ctx, path, content):
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    return str(registry.execute("write_file", {"path": path, "content": content}))


def _observed_write(ctx, path, root="active_workspace", *, receipt=True):
    """The loop's own record of a successful native write (what ``reviewable_effect_projection`` reads), with the typed
    receipt its writer publishes of the target its binding resolved (``git_repo_edit._with_path_facts``);
    ``receipt=False`` is a record without it."""
    import pathlib

    meta = {"resolved_root": str(pathlib.Path(ctx.active_repo_dir() if root == "active_workspace" else ctx.repo_dir)
                                 .resolve()), "changed_paths": [path]} if receipt else {}
    trace = ctx._execution_trace = getattr(ctx, "_execution_trace", None) or {"tool_calls": []}
    trace.setdefault("tool_calls", []).append({"tool": "write_file", "args": {"path": path, "root": root},
                                               "is_error": False, "status": "ok", "result": "Written 1 file",
                                               "tool_result_meta": meta})
    return trace


def test_an_external_git_write_reaches_the_floor_with_its_exact_copy_and_none_without_its_baseline(tmp_path, monkeypatch):
    """The CyberGym class (8 Nov 2026): a file written into the admitted external Git folder is production the
    Required floor reviews before delivery, no terminal capture needed; the subject names its exact copy, which a
    later write to the live path never changes. Without the folder's baseline (the defect) nothing was reviewed."""
    import hashlib
    import pathlib

    from ouroboros.tools.review_result import produced_material, result_review_at_delivery

    for baselined in (False, True):
        ctx = _floor_ctx(tmp_path / str(baselined), monkeypatch)
        sends: list[dict] = []
        monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
        if baselined:
            assert [row["surface_type"] for row in _baselined(ctx)["baseline"]["surfaces"]] == [
                "external_workspace", "system_repo"]
        _write(ctx, "report.md", "# Findings\n\n1. the first\n2. the second\n3. the third\n")
        trace, shown = {"tool_calls": []}, []
        held = result_review_at_delivery(ctx, "The report is in report.md.", trace, shown.append)
        if not baselined:
            assert held is False and sends == [] and trace["review_decision"]["trigger"] == "no_production"
            continue
        assert held is True and len(sends) == 3 and ": PASS." in shown[0]
        [item] = [file for file in produced_material(ctx)["files"] if file["path"].endswith("report.md")]
        copy = pathlib.Path(item["retained"])
        assert item["kind"] == "workspace change" and copy.read_text(encoding="utf-8").startswith("# Findings")
        assert hashlib.sha256(copy.read_bytes()).hexdigest() == item["sha256"]
        record = review_ledger.load_record(review_ledger.ledger_root(ctx), trace["review_runs"][0]["record_id"])
        from ouroboros.tools.review_result import _retained_subject_text

        subject = _retained_subject_text(ctx, record["subject"]["diff_sha"])
        assert f"exact copy: {copy}" in subject and "1. the first" in subject, "both seat kinds read the bytes"
        (ctx.workspace_root / "report.md").write_text("rewritten later\n", encoding="utf-8")
        assert copy.read_text(encoding="utf-8").startswith("# Findings"), "the reviewed copy never follows the live path"


def test_a_produced_symbolic_link_is_its_own_output_never_its_target(tmp_path, monkeypatch):
    """Astra, 9 Nov 2026: a link the task made is listed by its own path and exact link text (``readlink``), never by
    its target's path or bytes, which making the link did not produce. Two aliases of one target, a broken link and a
    relative one are each their own output; a rename or a retarget is a new subject that selects no earlier review."""
    import hashlib
    import os
    import pathlib

    from ouroboros.tools.review_result import produced_material, result_subject, running_result_review

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _baselined(ctx)
    owner_file = tmp_path / "owner-input.txt"
    owner_file.write_text("AN OWNER FILE THE TASK NEVER PRODUCED\n", encoding="utf-8")
    folder = ctx.workspace_root
    for name, target in (("a.txt", owner_file), ("alias.txt", owner_file), ("broken.txt", folder / "never-made.txt"),
                         ("relative.txt", "alias.txt")):
        (folder / name).symlink_to(target)

    def subject():
        return result_subject(ctx, SimpleNamespace(answer=""), governance_root=ctx.repo_dir, answer="Links made.")

    material = produced_material(ctx)
    links = {pathlib.Path(item["path"]).name: item for item in material["files"]}
    assert set(links) == {"a.txt", "alias.txt", "broken.txt", "relative.txt"}, material
    for name, item in links.items():
        text = os.readlink(folder / name)
        assert item["link"] == json.dumps(text) and "retained" not in item, item
        assert (item["size"], item["sha256"]) == (len(os.fsencode(text)), hashlib.sha256(os.fsencode(text)).hexdigest())
    first = subject()
    assert "AN OWNER FILE" not in json.dumps(material) and "AN OWNER FILE" not in first.diff_text
    assert f'symbolic link, its exact link text {links["a.txt"]["link"]}' in first.diff_text
    reviewing = [{"record_id": "review-of-a", "state": "pending", "subject": {"diff_sha": first.diff_sha}}]
    (folder / "a.txt").rename(folder / "b.txt")
    renamed = subject()
    assert renamed.diff_sha != first.diff_sha and running_result_review(reviewing, renamed.diff_sha) == ""
    (folder / "b.txt").unlink()
    (folder / "b.txt").symlink_to(folder / "another-target.txt")
    assert subject().diff_sha not in {first.diff_sha, renamed.diff_sha}, "a retargeted link is another output"


def test_registered_regular_file_does_not_cover_same_text_symlink(tmp_path):
    """A captured regular file and a later link with the same bytes are different output kinds."""
    from ouroboros.result_material import _file_identity, _same_file_kind

    regular = tmp_path / "result.txt"
    regular.write_text("target.txt", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to("target.txt")
    regular_identity = _file_identity(regular)
    link_identity = _file_identity(link)
    assert regular_identity["sha256"] == link_identity["sha256"]
    assert _same_file_kind(regular_identity, link_identity) is False


def test_a_process_write_in_an_unborn_admitted_folder_reaches_the_floor_before_any_commit(tmp_path, monkeypatch):
    """Astra, 8 Nov 2026: a root admitted to a freshly initialized Git folder (no commit yet) whose command writes
    its result. The real admission step baselines that folder against the empty tree beside the system repo, so the
    Required floor reviews the file a process created, with its exact copy. Before, the missing HEAD lost both
    baselines and the delivery read no_production with no review."""
    import pathlib
    import subprocess
    import sys

    from ouroboros.agent import OuroborosAgent
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.review_result import produced_material, result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    fresh = ctx.workspace_root.parent / "fresh"
    fresh.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=fresh, check=True)
    ctx.workspace_root = fresh
    host = SimpleNamespace(env=SimpleNamespace(repo_dir=ctx.repo_dir, budget_drive_root=None, drive_root=ctx.drive_root))
    OuroborosAgent._capture_mutation_baseline(host, {"id": ctx.task_id}, {}, ctx)  # the host's own admission step
    surfaces = load_task_result(ctx.drive_root, ctx.task_id)["mutation_evidence"]["baseline"]["surfaces"]
    assert sorted(row["surface_type"] for row in surfaces) == ["external_workspace", "system_repo"]
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))  # no safety LLM offline
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    registry.execute("run_command", {"cmd": [sys.executable, "-c", "open('first.txt', 'w').write('made by a process\\n')"]})
    assert (fresh / "first.txt").read_text(encoding="utf-8") == "made by a process\n"
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    trace, shown = {"tool_calls": []}, []
    assert result_review_at_delivery(ctx, "The result is in first.txt.", trace, shown.append) is True
    assert trace["review_decision"]["trigger"] == "observed_production" and len(sends) == 3 and ": PASS." in shown[0]
    [item] = [file for file in produced_material(ctx)["files"] if file["path"].endswith("first.txt")]
    assert item["kind"] == "workspace change"
    assert pathlib.Path(item["retained"]).read_text(encoding="utf-8") == "made by a process\n"


def test_an_observed_write_is_production_even_where_attribution_misses_it(tmp_path, monkeypatch):
    """No baseline, then a commit through the shell: Git attribution sees nothing, but the loop observed the native
    write, so the floor still reviews and names the file's current bytes; a read changes nothing."""
    from ouroboros.tools.review_result import produced_material, required_material, result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    trace = ctx._execution_trace = {"tool_calls": [{"tool": "read_file", "args": {"path": "README.md"},
                                                    "is_error": False, "status": "ok", "result": "text"}]}
    assert required_material(ctx, trace, "Read it.") == "", "a read and a named old README are not production"
    _write(ctx, "final.txt", "the produced bytes\n")
    shared.git(ctx.workspace_root, "add", "final.txt")
    shared.git(ctx.workspace_root, "commit", "-qm", "task output")
    trace = _observed_write(ctx, "final.txt")
    produced = produced_material(ctx)
    [item] = [file for file in produced["files"] if file["path"].endswith("final.txt")]
    assert item["kind"] == "written file" and item["retained"] and produced["observed"]
    assert required_material(ctx, trace, "Done.") == "observed_production"
    assert result_review_at_delivery(ctx, "Done.", trace, lambda _text: None) is True and len(sends) == 3


def _loop_call(ctx, tool, args):
    """One model call as the loop runs it (``_execute_single_tool`` -> ``process_tool_results``): the trace row the
    result review reads, with the producer's typed outcome (``tool_result_meta``)."""
    import json
    import pathlib
    from unittest import mock

    from ouroboros import loop_tool_execution as execution
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    trace = ctx._execution_trace = getattr(ctx, "_execution_trace", None) or {"tool_calls": []}
    call = {"id": f"call-{len(trace['tool_calls'])}", "function": {"name": tool, "arguments": json.dumps(args)}}
    with mock.patch("ouroboros.safety.check_safety", lambda *_a, **_kw: (True, "")):
        row = execution._execute_single_tool(registry, call, pathlib.Path(ctx.drive_root) / "logs", ctx.task_id)
    execution.process_tool_results([row], [], trace, lambda *_a, **_kw: None, registry)
    return trace["tool_calls"][-1]


def test_rewriting_the_bytes_a_file_already_holds_produces_nothing_and_buys_no_wave(tmp_path, monkeypatch):
    """A same-byte native write (8 Nov 2026 follow-up): write_file, edit_text, apply_patch and edit_batch find the exact
    bytes already there, write nothing and type the call ``completed_no_effect``, so no reader counts it and Required
    buys nothing; a mixed batch lists only its changed member. The controls stay production: changed bytes, and a
    changed write in an ordinary folder whose capture failed."""
    import pathlib

    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_result import produced_material, required_material, result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _baselined(ctx)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    target = ctx.workspace_root / "app.py"
    before = (target.read_bytes(), target.stat().st_mtime_ns)
    for tool, args in (("write_file", {"path": "app.py", "content": "VALUE = 1\n"}),
                       ("edit_text", {"path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 1"}),
                       ("apply_patch", {"patch": "*** Update File: app.py\n-VALUE = 1\n+VALUE = 1\n"}),
                       ("edit_batch", {"edits": [{"path": "app.py", "old_str": "VALUE = 1", "new_str": "VALUE = 1"}]})):
        row = _loop_call(ctx, tool, args)
        assert row["is_error"] is False and row["tool_result_meta"]["operation_outcome"] == "completed_no_effect", row
        assert row["result"].startswith("✅ Unchanged: active_workspace:app.py already held exactly this content")
    assert (target.read_bytes(), target.stat().st_mtime_ns) == before, "nothing was written"
    trace = ctx._execution_trace
    assert produced_material(ctx)["observed"] == [] and produced_material(ctx)["files"] == []
    assert result_review_at_delivery(ctx, "app.py already holds VALUE = 1.", trace, lambda _t: None) is False
    assert sends == [] and trace["review_decision"]["trigger"] == "no_production"

    changed = _loop_call(ctx, "write_file", {"files": [{"path": "app.py", "content": "VALUE = 2\n"},
                                                      {"path": "lib.py", "content": "LIB = 'base'\n"}]})
    assert changed["tool_result_meta"] == {"resolved_root": str(ctx.workspace_root.resolve()),
                                           "changed_paths": ["app.py"], "unchanged_paths": ["lib.py"]}
    assert not changed["is_error"]
    assert [(item["kind"], pathlib.Path(item["path"]).name) for item in produced_material(ctx)["files"]] == [
        ("workspace change", "app.py")], "the batch's unchanged member is no produced material"
    assert required_material(ctx, trace, "VALUE is 2.") == "observed_production"

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "notes.txt").write_bytes(b"kept\n")
    folder = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.repo_dir, drive_root=ctx.drive_root,
                         workspace_root=plain, workspace_mode="external", task_id="task-plain")
    same = _loop_call(folder, "write_file", {"path": "notes.txt", "content": "kept\n"})
    assert same["tool_result_meta"]["operation_outcome"] == "completed_no_effect" and "Retained" not in same["result"]
    assert required_material(folder, folder._execution_trace, "Kept.") == "", "no new result is captured either"

    def full_disk(*_a, **_kw):
        raise OSError("No space left on device")

    monkeypatch.setattr("ouroboros.artifacts.copy_file_to_task_artifacts", full_disk)
    failed = _loop_call(folder, "write_file", {"path": "notes.txt", "content": "changed\n"})
    assert "OUTPUT_CAPTURE_FAILED" in failed["result"] and "operation_outcome" not in failed["tool_result_meta"]
    produced = produced_material(folder)
    assert produced["observed"] and [item["kind"] for item in produced["files"]] == ["written file"]
    assert required_material(folder, folder._execution_trace, "Changed.") == "observed_production"

    (plain / "crlf.txt").write_bytes(b"kept\r\n")  # one line ending apart from the payload: different bytes, on every OS
    other = _loop_call(folder, "write_file", {"path": "crlf.txt", "content": "kept\n"})
    assert "operation_outcome" not in other["tool_result_meta"] and (plain / "crlf.txt").read_bytes() == b"kept\n"


@pytest.mark.parametrize("letter", ["a", "я"])
def test_large_mixed_write_reports_incomplete_path_facts_without_inventing_changes(tmp_path, monkeypatch, letter):
    """The typed receipt's limit measures serialized bytes. A cut unchanged-path list leaves the changed list whole,
    so nothing unchanged becomes produced; a cut changed-path list names its gap and never guesses the rest, which
    the folder's own attribution still lists."""
    import pathlib

    from ouroboros.tools.review_result import produced_material, required_material

    ctx = _floor_ctx(tmp_path, monkeypatch)
    names = [f"{i:02d}-{letter * 90}.txt" for i in range(50)]
    for name in names:
        (ctx.workspace_root / name).write_bytes(b"kept\n")  # the payload's exact bytes on every OS
    shared.git(ctx.workspace_root, "add", ".")
    shared.git(ctx.workspace_root, "commit", "-qm", "fixture inputs")
    _baselined(ctx)
    row = _loop_call(ctx, "write_file", {"files": [{"path": "app.py", "content": "VALUE = 2\n"}]
                    + [{"path": name, "content": "kept\n"} for name in names]})
    assert row["is_error"] is False, row
    meta = row["tool_result_meta"]
    assert meta["changed_paths"] == ["app.py"] and meta["unchanged_paths_omitted"] > 0
    assert "changed_paths_omitted" not in meta
    material = produced_material(ctx)
    assert [(item["kind"], pathlib.Path(item["path"]).name) for item in material["files"]] == [
        ("workspace change", "app.py")]
    assert not [gap for gap in material["issues"] if "typed receipt" in gap], material["issues"]
    assert required_material(ctx, ctx._execution_trace, "Changed.") == "observed_production"

    many = _loop_call(ctx, "write_file", {"files": [{"path": name, "content": "changed\n"} for name in names]})
    assert many["is_error"] is False, many
    cut = many["tool_result_meta"]
    assert cut["changed_paths_omitted"] > 0 and len(cut["changed_paths"]) + cut["changed_paths_omitted"] == len(names)
    material = produced_material(ctx)
    assert any("more path(s) than its typed receipt could name" in gap for gap in material["issues"]), material["issues"]
    assert sorted(pathlib.Path(item["path"]).name for item in material["files"]) == sorted(["app.py", *names]), \
        "the folder's attribution lists every change; the receipt's cut invents none"


@pytest.mark.parametrize("folder_kind", ["git", "plain"])
@pytest.mark.parametrize("tool", ["write_file", "edit_text", "apply_patch", "edit_batch"])
def test_a_write_through_a_link_lists_the_target_it_wrote_never_the_one_the_link_names_later(
        tmp_path, monkeypatch, tool, folder_kind):
    """Astra, 10 Nov 2026: each native editor writes through ``alias.txt -> written.txt`` to the target its binding
    resolved when it wrote, and its typed receipt names that target. Retargeting the link afterwards to an owner file
    the call never touched never lists that file, its path or its bytes, in the material or in the reviewed subject,
    in an admitted Git folder or an ordinary one; a call record without the receipt names a gap, its arguments are
    never resolved again."""
    import pathlib

    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_result import produced_material, result_subject

    ctx = _floor_ctx(tmp_path, monkeypatch)
    if folder_kind == "plain":
        plain = tmp_path / "plain"
        plain.mkdir()
        ctx = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.repo_dir, drive_root=ctx.drive_root,
                          workspace_root=plain, workspace_mode="external", task_id="task-plain")
    folder = pathlib.Path(ctx.workspace_root)
    (folder / "written.txt").write_text("before\n", encoding="utf-8")
    (folder / "untouched.txt").write_text("OWNER BYTES THE CALL NEVER TOUCHED\n", encoding="utf-8")
    (folder / "alias.txt").symlink_to("written.txt")
    if folder_kind == "git":
        shared.git(folder, "add", ".")
        shared.git(folder, "commit", "-qm", "fixture inputs")
        _baselined(ctx)
    args = {"write_file": {"path": "alias.txt", "content": "after\n"},
            "edit_text": {"path": "alias.txt", "old_str": "before", "new_str": "after"},
            "apply_patch": {"patch": "*** Update File: alias.txt\n-before\n+after\n"},
            "edit_batch": {"edits": [{"path": "alias.txt", "old_str": "before", "new_str": "after"}]}}[tool]
    row = _loop_call(ctx, tool, args)
    assert row["is_error"] is False, row
    assert (folder / "written.txt").read_text(encoding="utf-8") == "after\n" and (folder / "alias.txt").is_symlink()
    (folder / "alias.txt").unlink()
    (folder / "alias.txt").symlink_to("untouched.txt")  # retargeted after the write

    def never_the_owner_file(material, subject_text):
        assert not [item for item in material["files"] if pathlib.Path(item["path"]).name == "untouched.txt"], material
        assert "OWNER BYTES" not in json.dumps(material) and "OWNER BYTES" not in subject_text

    material = produced_material(ctx)
    never_the_owner_file(material, result_subject(ctx, SimpleNamespace(answer=""), governance_root=ctx.repo_dir,
                                                  answer="Written.").diff_text)
    assert "written.txt" in {pathlib.Path(item["path"]).name for item in material["files"]}, material
    assert row["tool_result_meta"]["changed_paths"] == ["written.txt"], row["tool_result_meta"]
    assert row["tool_result_meta"]["resolved_root"] == str(folder.resolve())
    _observed_write(ctx, "alias.txt", receipt=False)  # a record without its writer's receipt
    material = produced_material(ctx)
    assert any("carries no receipt of the targets it resolved" in gap for gap in material["issues"]), material
    never_the_owner_file(material, "")


@pytest.mark.parametrize("tool", ["write_file", "edit_text", "apply_patch", "edit_batch"])
def test_partial_native_write_remains_production_when_its_capture_failed(tmp_path, monkeypatch, tool):
    """A disk/capture failure does not erase the writer's known landed paths or make the call successful."""
    from ouroboros import artifacts
    from ouroboros.tools import edit_ops, git
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_result import produced_material, required_material, result_review_at_delivery

    original = _floor_ctx(tmp_path, monkeypatch)
    folder = tmp_path / "plain"
    folder.mkdir()
    ctx = ToolContext(repo_dir=original.repo_dir, system_repo_dir=original.repo_dir,
                      drive_root=original.drive_root, workspace_root=folder, workspace_mode="external",
                      task_id="partial-native")
    for name in ("first.txt", "second.txt"):
        (folder / name).write_text("before\n", encoding="utf-8")
    copy = artifacts.copy_file_to_task_artifacts

    def capture_unavailable(*args, **kwargs):
        if kwargs.get("kind") == "user_file":
            raise OSError("fixture: artifact disk unavailable")
        return copy(*args, **kwargs)

    monkeypatch.setattr(artifacts, "copy_file_to_task_artifacts", capture_unavailable)
    if tool == "write_file":
        (folder / "second.txt").unlink()
        (folder / "second.txt").mkdir()  # actual second-destination failure, after the first write
    else:
        writer = git if tool == "edit_text" else edit_ops
        write = writer.write_text

        def interrupted_write(path, content):
            if path.name == "second.txt":
                raise OSError("fixture: disk write failed")
            write(path, content)
            if tool == "edit_text":
                raise OSError("fixture: write landed before I/O failure")

        monkeypatch.setattr(writer, "write_text", interrupted_write)
    args = {"write_file": {"files": [{"path": name, "content": "after\n"}
                                     for name in ("first.txt", "second.txt")]},
            "edit_text": {"path": "first.txt", "old_str": "before", "new_str": "after"},
            "apply_patch": {"patch": "*** Update File: first.txt\n-before\n+after\n"
                                      "*** Update File: second.txt\n-before\n+after\n"},
            "edit_batch": {"edits": [{"path": name, "old_str": "before", "new_str": "after"}
                                      for name in ("first.txt", "second.txt")]}}[tool]
    row = _loop_call(ctx, tool, args)
    assert row["is_error"] is True and not row.get("artifact_registered"), row
    assert (folder / "first.txt").read_text(encoding="utf-8") == "after\n"
    material = produced_material(ctx)
    assert material["observed"] and any(item["path"].endswith("first.txt") for item in material["files"]), material
    assert required_material(ctx, ctx._execution_trace, "Partial write retained.") == "observed_production"
    sends = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    assert result_review_at_delivery(ctx, "Partial write retained.", ctx._execution_trace, lambda _text: None)
    assert len(sends) == 3


def test_an_answer_its_contract_requires_reviewed_is_reviewed_without_any_file(tmp_path, monkeypatch):
    """``task_contract.review_answer``: Required reviews the whole answer (owner, 8 Nov 2026); without it a plain
    text answer stays the mind's own call, and the record says why nothing ran."""
    from ouroboros.tools.review_result import result_review_at_delivery

    for required in (False, True):
        ctx = _floor_ctx(tmp_path / str(required), monkeypatch)
        ctx.task_contract = {"review_answer": True} if required else {}
        sends: list[dict] = []
        monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
        trace = {"tool_calls": []}
        held = result_review_at_delivery(ctx, "The conclusion: X causes Y, for three reasons.", trace, lambda _t: None)
        assert held is required and len(sends) == (3 if required else 0)
        assert trace["review_decision"]["trigger"] == ("answer_required" if required else "no_production")


def test_after_a_received_fail_the_fixed_result_is_the_authors_explicit_acceptance_and_buys_nothing(tmp_path, monkeypatch):
    """Required + Advisory (owner, 8 Nov 2026): A fails, the author fixes it as B. B is not reviewed again: the
    earlier critique is put before the author once, its next finish accepts B with its reason, beside A's verdict.
    That acceptance never passes to C or to B under new owner words."""
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.project_dialogue import completion_status_label
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    trace, shown = {"tool_calls": []}, []
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True  # A's FAIL, first
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is True  # B: the choice, once
    assert "An earlier version of your result was reviewed" in shown[-1] and "three findings" in shown[-1]
    ctx._completion_selected = {"action": "finish", "rationale": "Counted again: three findings are listed now."}
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is False and len(sends) == 3
    [run] = trace["review_runs"]
    finish = run["informed_finish"]
    assert run["earlier_revision"] is True and finish["subject_sha"] == run["binding_hash"] != run["reviewed_subject_sha"]
    assert finish["rationale"].startswith("Counted again") and finish["outcomes"] and run["aggregate_signal"] == "FAIL"
    review = _review_axis(trace)
    assert (review["status"], review["author_finish"]) == ("fail", "author_finish")
    assert review["acceptance_decision"]["author_disposition"]["rationale"].startswith("Counted again")
    objective = _objective_axis(review)
    assert (objective["status"], objective["source"]) == ("pass", "author_acceptance")
    record = {"status": "completed", "outcome_axes": {"execution": {"status": "ok"}, "review": review, "objective": objective}}
    assert completion_status_label(record, {}) == "Done with warnings"

    assert result_review_at_delivery(ctx, "FINAL ANSWER: 4", trace, shown.append) is True, "C asks again"
    assert "author_finish" not in _review_axis(trace) and len(sends) == 3, "B's acceptance never covers C"
    ctx._owner_directives = [{"source": "owner_mailbox", "content": "State the units too.", "msg_id": "m-9"}]
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is True, "new words: asked again"
    assert "author_finish" not in _review_axis(trace) and len(sends) == 3
    assert "State the units too." in shown[-1] and "do they change what was asked?" in shown[-1], "asked, LLM-first"
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is False and len(sends) == 3


def test_an_acceptance_never_authorizes_another_candidate_and_a_legacy_one_stays_readable():
    """F1: an informed finish (legacy ``True`` or bound to its subject) counts only on a current run of the subject
    it accepted; a superseded run keeps its critique and never carries its acceptance to the delivered answer."""
    from ouroboros.outcomes import _objective_axis, _review_axis

    def run(**facts):
        return {"surface": "result", "authority": "host_root", "panel_id": "rl-a", "record_id": "rl-a",
                "binding_hash": "subject-a", "aggregate_signal": "FAIL", "aggregate": "FAIL", **facts}

    for finish in (True, {"subject_sha": "subject-a", "record_ids": ["rl-a"], "outcomes": ["x"]}):
        stale = {"review_runs": [run(informed_finish=finish, superseded_by_revision="candidate-2")]}
        review = _review_axis(stale)
        assert review["status"] == "fail" and "author_finish" not in review, "the stale FAIL stands, unaccepted"
        assert _objective_axis(review)["status"] == "fail"
        current = _review_axis({"review_runs": [run(informed_finish=finish)]})
        assert current["author_finish"] == "author_finish", "on its own current subject the acceptance reads"
    misbound = _review_axis({"review_runs": [run(informed_finish={"subject_sha": "subject-b"})]})
    assert "author_finish" not in misbound, "an acceptance of another subject authorizes nothing here"


def test_a_stale_capture_never_hides_a_rewritten_original_and_a_large_file_keeps_its_exact_copy(tmp_path, monkeypatch):
    """A registered capture stands for its original only while the original holds its bytes; a 17 MiB result keeps
    an exact readable copy, never a gap (the existing verified copy, a clone where the filesystem gives one)."""
    import hashlib
    import pathlib

    from ouroboros.artifacts import copy_file_to_task_artifacts
    from ouroboros.tools.review_result import produced_material

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _baselined(ctx)
    original = ctx.workspace_root / "out.txt"
    original.write_text("version A\n", encoding="utf-8")
    copy_file_to_task_artifacts(ctx, original, kind="user_file")

    def listed():
        produced = produced_material(ctx)
        assert not [issue for issue in produced["issues"] if "could not" in issue], produced["issues"]
        return {(pathlib.Path(item["path"]).name, item["kind"]): item for item in produced["files"]}

    (ctx.workspace_root / "other.txt").write_text("a second, distinct result\n", encoding="utf-8")
    _observed_write(ctx, "out.txt")  # the native write that produced the original, as the loop recorded it
    files = listed()
    assert ("out.txt", "workspace change") not in files and ("out.txt", "written file") not in files, \
        "the healthy capture stands for the original, however it is named again"
    assert ("other.txt", "workspace change") in files, "a covered original never stops the attribution after it"
    original.write_text("version B\n", encoding="utf-8")
    files = listed()
    assert pathlib.Path(files[("out.txt", "artifact")]["retained"]).read_text() == "version A\n"
    assert pathlib.Path(files[("out.txt", "workspace change")]["retained"]).read_text() == "version B\n"
    large = ctx.workspace_root / "data.bin"
    large.write_bytes(b"\1" * (17 * 1024 * 1024))
    item = listed()[("data.bin", "workspace change")]
    assert "retained_gap" not in item and hashlib.sha256(pathlib.Path(item["retained"]).read_bytes()).hexdigest() == item["sha256"]
    (ctx.workspace_root / "latin.txt").write_bytes("caf\u00e9 cr\u00e8me\n".encode("latin-1"))
    from ouroboros.result_material import answer_text

    produced = produced_material(ctx)
    contents, lines = produced["contents_section"], {pathlib.Path(line.split(" (", 1)[0][2:]).name: line for line in
                                                     answer_text(reply="", produced=produced, verification="none")
                                                     .splitlines() if line.startswith("- ")}
    assert "; not UTF-8 text, no excerpt; exact copy: " in lines["latin.txt"], "not UTF-8: said on its own line"
    assert "latin.txt" not in contents and "caf" not in contents, "no bytes silently dropped as exact"
    # 0x01 bytes hold no NUL and decode as UTF-8: text by the excerpt reader's own limits, excerpted, its line plain.
    assert "no excerpt" not in lines["data.bin"]
    assert f"### {ctx.workspace_root.resolve() / 'data.bin'} (its first " in contents


def test_an_excerpt_says_the_true_cut_and_a_spent_budget_is_one_sentence(tmp_path):
    """Opus, 8 Nov 2026: a text file with no line break in its read (one-line JSON, minified code), only CR breaks,
    or a first line longer than its share shows a bounded prefix cut on a character boundary and says so, never
    "budget is spent" with the budget unused. K14: only text copies share the budget; a copy that is not UTF-8 text,
    or cannot be read, is marked on its row for its own line (``classify_copies``, before the excerpts are rendered);
    once the budget is spent one sentence says so and names no file again (the inventory above names every file)."""
    from ouroboros.result_excerpts import classify_copies, contents_section

    def retained(name, data, live=True):
        path = tmp_path / name
        if live:
            path.write_bytes(data)
        return {"path": f"/work/{name}", "retained": str(path), "size": len(data)}

    one_line = retained("one.json", ('{"key": "' + "é" * 40000 + '"}').encode("utf-8"))
    cr_only = retained("cr.txt", b"first\rsecond\r" + b"x" * 70000)
    whole = retained("whole.txt", b"alpha\nbeta\n")
    latin = retained("latin.txt", "café\n".encode("latin-1") * 10)
    section = contents_section(classify_copies([one_line, cr_only, whole, latin]), 6000)
    assert "budget is spent" not in section, section[:400]
    head, rest = section.split("### /work/one.json (its first 2000 characters shown; the rest is in its retained copy)\n")
    assert rest.split("\n", 2)[1] == ('{"key": "' + "é" * 40000)[:2000], "an exact prefix on a character boundary"
    assert "### /work/cr.txt (its first 2 lines shown; the rest is in its retained copy)" in section
    assert "### /work/whole.txt (the whole file shown)" in section
    assert latin["not_text"] == "" and "latin.txt" not in section, "not UTF-8: its own line's fact, of no named kind"

    lines = retained("lines.txt", ("z" * 99 + "\n").encode("utf-8") * 200)
    ghost = retained("never-read.txt", b"0123456789", live=False)  # its read fails: its own line names that
    later = retained("later.txt", b"never excerpted\n")
    spent = contents_section(classify_copies([lines, ghost, later]), 1000)
    assert "### /work/lines.txt (its first 10 lines shown; the rest is in its retained copy)" in spent
    assert ghost["unread"] == "FileNotFoundError" and "never-read" not in spent and "later" not in spent
    assert spent.endswith("A text file above without an excerpt here was not excerpted: the excerpt budget is spent; "
                          "its retained copy holds it.")


def test_each_retained_copy_says_once_on_its_own_line_whether_it_is_text(tmp_path):
    """K14 W4: text or not is the excerpt reader's own limit (a NUL or a failed UTF-8 decode), never a signature, and
    what a file that is not text is comes from its first bytes, never its name. A PNG, a BMP, a compressed PDF, a deck,
    an MP4, a WebM, an Ogg file and a WAV each say "not text: <kind>, no excerpt" on their own line and have no
    excerpt, a container whose tracks its header does not tell named as that container; a UTF-8 CSV that begins "BM25"
    (BMP's two letters), a textual PDF, 0x01 bytes and an empty file stay text and are excerpted; Latin-1, a Latin-1
    "BM25" table included (no bitmap header), is "not UTF-8 text"; an unreadable copy says so. Only the text files
    share the budget, in any order and at a zero budget; hundreds of text files past a spent budget are not named
    again."""
    import io
    import zipfile

    from PIL import Image

    from ouroboros.result_excerpts import classify_copies, contents_section
    from ouroboros.result_material import answer_text
    from tests.test_tool_usability_slice import _write_pdf

    def _row(name, data, live=True):
        path = tmp_path / name
        if live:
            path.write_bytes(data)
        return {"path": f"/work/{name}", "retained": str(path), "kind": "written file", "size": len(data),
                "sha256": "digest"}

    png, bmp, deck = io.BytesIO(), io.BytesIO(), io.BytesIO()
    Image.new("RGB", (8, 8), "#284576").save(png, format="PNG")
    Image.new("RGB", (4, 4), "#284576").save(bmp, format="BMP")
    with zipfile.ZipFile(deck, "w") as archive:
        archive.writestr("ppt/slides/slide1.xml", "<p:sld><a:t>Quarter results</a:t></p:sld>")
    kinds = {"cover.png": (png.getvalue(), "a PNG image"), "scan.bmp": (bmp.getvalue(), "a BMP image"),
             "report.pdf": (_write_pdf(tmp_path / "r.pdf", ["Alpha"], binary=True).read_bytes(), "a PDF"),
             "deck.pptx": (deck.getvalue(), "a ZIP archive"),
             "clip.mp4": (b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 32, "an MP4 file"),
             "film.webm": (b"\x1aE\xdf\xa3\x9fB\x86\x81\x01B\x82\x84webmB\x87\x81\x04" + b"\x00" * 16, "a WebM file"),
             "sound.ogg": (b"OggS\x00\x02" + b"\x00" * 20 + b"\x01\x1e\x01vorbis", "an Ogg media file"),
             "voice.wav": (b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00", "a WAV sound file")}
    texts = {"scores.csv": b"BM25 scores,rank\nbm25,1\n", "plain.pdf": _write_pdf(tmp_path / "p.pdf", ["Beta"]).read_bytes(),
             "control.bin": b"\x01" * 64, "empty.txt": b""}
    rows = [_row(name, data) for name, (data, _kind) in kinds.items()]
    rows[1:1] = [_row(name, data) for name, data in texts.items()]  # text among the binaries
    rows += [_row("latin.txt", "café\n".encode("latin-1")), _row("bm25.csv", "BM25 scores,rang\ncafé,1\n".encode("latin-1")),
             _row("gone.txt", b"lost", live=False)]
    section = contents_section(classify_copies(rows), 6000)
    text = answer_text(reply="", produced={"files": rows, "contents_section": section}, verification="none")
    line = {row["path"]: next(said for said in text.splitlines() if said.startswith(f"- {row['path']} (")) for row in rows}
    for name, (_data, kind) in kinds.items():
        assert f"; not text: {kind}, no excerpt; exact copy: " in line[f"/work/{name}"], line[f"/work/{name}"]
        assert f"### /work/{name} " not in section
    for name in texts:
        assert "no excerpt" not in line[f"/work/{name}"] and f"### /work/{name} (the whole file shown)" in section
    for name in ("latin.txt", "bm25.csv"):
        assert "; not UTF-8 text, no excerpt; exact copy: " in line[f"/work/{name}"] and name not in section
    assert "BMP" not in line["/work/bm25.csv"], "two letters are no bitmap: no header, no kind"
    assert "; its copy could not be read (FileNotFoundError), no excerpt; exact copy: " in line["/work/gone.txt"]

    big = [_row(f"big{index}.txt", ("y" * 99 + "\n").encode() * 100) for index in (1, 2)]
    shared = contents_section(classify_copies([big[0], _row("a.png", png.getvalue()), big[1],
                                               _row("b.png", png.getvalue())]), 4000)
    assert "### /work/big1.txt (its first 20 lines shown;" in shared, "the two text files alone share the 4000"
    zero = [_row("z.txt", b"zeta\n"), _row("z.png", png.getvalue())]
    assert contents_section(classify_copies(zero), 0).endswith("the excerpt budget is spent; its retained copy holds it.")
    assert zero[1]["not_text"] == "a PNG image" and "not_text" not in zero[0], "a zero budget still says what is text"
    many = [_row(f"page{index:03}.js", ("x" * 500 + "\n").encode()) for index in range(300)]
    pages = contents_section(classify_copies(many), 16_000)
    named = [row["path"] for row in many if row["path"] in pages]
    assert 0 < len(named) < 40 and all(pages.count(path) == 1 for path in named), len(named)
    assert pages.endswith("its retained copy holds it."), "no second list of the files past the budget"


def test_every_delivery_says_why_its_result_was_not_reviewed(tmp_path, monkeypatch):
    from ouroboros.tools.review_result import result_review_at_delivery

    for mode, trigger in (("off", "mode_off"), ("auto", "not_requested"), ("required", "no_production")):
        ctx = _floor_ctx(tmp_path / mode, monkeypatch, mode=mode)
        trace = {"tool_calls": []}
        assert result_review_at_delivery(ctx, "A short reply.", trace, lambda _text: None) is False
        assert trace["review_decision"] == {"mode": mode, "trigger": trigger}
        from ouroboros.outcomes import _review_axis
        assert _review_axis(trace)["eligibility"] == "not_eligible"
        assert _review_axis(trace)["mode"] == mode


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_a_review_whose_row_went_to_the_archive_is_still_this_results_review(tmp_path, monkeypatch, mode):
    """The reviewer said FAIL, then another task's record rotated the index: the objection is handed over and bound at
    delivery, nothing is bought again, and the decision never says a review was not requested."""
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx, sends, shown, trace = _floor_ctx(tmp_path, monkeypatch, mode=mode), [], [], {"tool_calls": []}
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    answer, root = "The summary is in summary.md.", review_ledger.ledger_root(ctx)
    record_id = run_review_change(ctx, subject="result", answer=answer)["record_id"]
    with monkeypatch.context() as full:
        full.setattr(review_ledger, "INDEX_MAX_BYTES", 1)
        review_ledger.write_record(root, review_ledger.ReviewLedgerRecord(
            record_id=review_ledger.new_record_id(), state="settled", task_id="another-task", surface="result",
            verdict={"aggregate": "PASS"}))
    assert record_id not in review_ledger.index_path(root).read_text(encoding="utf-8")

    assert result_review_at_delivery(ctx, answer, trace, shown.append) is True
    [run] = trace["review_runs"]
    assert (run["record_id"], run["aggregate_signal"], len(sends)) == (record_id, "FAIL", 3) and "FAIL" in shown[0]
    assert trace["review_decision"]["trigger"] == "review_run"


@pytest.mark.parametrize("mode, plain", [("auto", "not_requested"), ("required", "no_production")])
def test_review_records_that_cannot_be_read_are_said_so_and_hold_nothing(tmp_path, monkeypatch, mode, plain):
    """An archive nobody can list, or a segment nobody can open, may hide this result's review: the delivery looks
    twice, its decision says so and it goes, its ending untouched. The next one, on a folder that reads again, says
    the plain reason."""
    from ouroboros.outcomes import _review_axis
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx, held = _floor_ctx(tmp_path, monkeypatch, mode=mode), []
    segment = review_ledger.ledger_dir(review_ledger.ledger_root(ctx), create=True) / "index.20260101T000000.jsonl"
    segment.write_text(json.dumps({"record_id": "rl-other", "revision": 1, "task_id": "another-task"}) + "\n", encoding="utf-8")

    def decided():
        trace = {"tool_calls": []}
        assert result_review_at_delivery(ctx, "A short reply.", trace, held.append) is False and held == []
        return trace["review_decision"], _review_axis(trace)["status"]

    looks: list = []
    with monkeypatch.context() as broken:
        broken.setattr(review_ledger, "_index_segments",
                       lambda _root, gaps=None: looks.append(1) or gaps.add("unlistable_archive") or [])
        assert decided() == ({"mode": mode, "trigger": "records_unread",
                              "reason": "review records read in part: unlistable_archive"}, "skipped")
    assert len(looks) == 2
    with monkeypatch.context() as broken:
        broken.setattr(type(segment), "stat", lambda path, _stat=type(segment).stat, **kwargs: (_ for _ in ()).throw(
            PermissionError(13, "denied")) if path == segment else _stat(path, **kwargs))
        assert decided() == ({"mode": mode, "trigger": "records_unread",
                              "reason": "review records read in part: unreadable_segment"}, "skipped")
    assert decided() == ({"mode": mode, "trigger": plain}, "skipped")
    # A damaged row stays for months and names nobody: every later answer keeps its plain reason, the row beside it.
    with review_ledger.index_path(review_ledger.ledger_root(ctx)).open("a", encoding="utf-8") as index:
        index.write('{"record_id": "rl-torn", "task_')
    assert decided() == ({"mode": mode, "trigger": plain, "reason": "review records read in part: malformed_jsonl"}, "skipped")


@pytest.mark.parametrize("reviewed_before", [False, True], ids=["an-archive-segment", "every-record-of-an-earlier-review"])
def test_records_nobody_can_open_cost_no_finished_answer(tmp_path, monkeypatch, reviewed_before):
    """Required: this result's review may be paid already in a record nobody can open, so none is bought over it, the
    log names what was not read, and the finished answer leaves with the reason instead of ending in an internal error."""
    from ouroboros.tools import review_result

    ctx, sends, trace = _floor_ctx(tmp_path, monkeypatch), [], {"tool_calls": []}
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    monkeypatch.setattr(review_result, "required_material", lambda *_args, **_kwargs: "observed_production")
    segment = review_ledger.ledger_dir(review_ledger.ledger_root(ctx), create=True) / "index.20260101T000000.jsonl"
    segment.write_text("{}\n", encoding="utf-8")
    if reviewed_before:
        assert review_result.result_review_at_delivery(ctx, "The summary is in summary.md.", {"tool_calls": []}, sends.append)
        assert review_ledger.recent_records(review_ledger.ledger_root(ctx), ctx.task_id, limit=5, surface="result")
        sends.clear()
    denied = (lambda path: path.parent == segment.parent) if reviewed_before else (lambda path: path == segment)
    monkeypatch.setattr(type(segment), "open", lambda path, *args, _open=type(segment).open, **kwargs: (
        _ for _ in ()).throw(PermissionError(13, "denied")) if denied(path) else _open(path, *args, **kwargs))
    logged = []
    monkeypatch.setattr(review_result.log, "warning", lambda text, *args, **_kwargs: logged.append(text % args))

    assert review_result.result_review_at_delivery(ctx, "The summary is in summary.md.", trace, sends.append) is False
    assert sends == [] and trace["review_decision"]["trigger"] == "not_dispatched"
    assert "could not be read; no review was sent" in trace["review_decision"]["reason"]
    assert any("read in part: unreadable_segment" in line for line in logged), logged


def test_a_busy_review_state_is_called_busy_and_costs_no_finished_answer(tmp_path, monkeypatch):
    from ouroboros.tools import review_change_custody, review_result

    def busy(*_args):
        raise TimeoutError("Could not acquire review state lock")  # what ``ReviewStateLockError`` is

    ctx, trace = _floor_ctx(tmp_path, monkeypatch), {"tool_calls": []}
    monkeypatch.setattr(review_result, "required_material", lambda *_args, **_kwargs: "observed_production")
    monkeypatch.setattr(review_change_custody, "open_change_round", busy)
    assert review_result.result_review_at_delivery(ctx, "The summary is in summary.md.", trace, lambda _text: None) is False
    assert trace["review_decision"]["trigger"] == "not_dispatched"
    assert "The review state is busy; no review was sent" in trace["review_decision"]["reason"]


@pytest.mark.parametrize("late, warning", [("PASS", ""), ("PASS", "receipt_absent"), ("FAIL", "receipt_absent")])
def test_a_reasoned_pending_finish_warns_until_a_late_pass_of_its_exact_subject_resolves_it(tmp_path, monkeypatch, late,
                                                                                           warning):
    """Required + Advisory (owner, 8 Nov 2026): the author may finish while the floor's review still runs, with its
    reason; the task is Done with warnings and the review stays owed. When that review settles after the task ended,
    the real late path keeps its mark, and only a PASS of exactly the delivered subject clears the warning it caused.
    A warning the review never answered (Astra, 8 Nov: ``receipt_absent``) stays in the record; nothing examined the
    result is a detail, so after that PASS the headline is Done (owner, 9 Nov 2026)."""
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.outcomes import _merge_objective_warning, _objective_axis, _review_axis
    from ouroboros.project_dialogue import completion_status_label, outcome_phase
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    pending, _starts = _pending_then_answering_seat("t2", "invocation-t2")

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        actor = pending(request, slot, actor, retry_state=retry_state, pending_invocation_checkpoint=pending_invocation_checkpoint)
        if slot.slot_id == "t2" and retry_state.get("pending_invocation_id") != "invocation-t2":  # the unprepared start
            actor.usage = {**actor.usage, "review_source_delivery": {"service_gap": "scratch_unavailable"}}
        if late == "FAIL" and slot.slot_id == "t2" and retry_state.get("pending_invocation_id") == "invocation-t2":
            actor.raw_text = CRITICAL  # the late answer of the seat that was still running
        return actor

    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    trace, shown = {"tool_calls": []}, []
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
    assert "still running" in shown[-1] and "pending_review=finish and a rationale" in shown[-1]
    assert "Light" in shown[-1] and "may cost" in shown[-1] and "at $0" not in shown[-1]
    assert '"seat_id": "t1"' not in shown[-1], "the seats that answered were not handed back by that hold"
    from ouroboros.helper_receipt import service_gaps
    assert f"Reviewer seat t2: {service_gaps('scratch_unavailable')[0]}" in shown[-1], \
        "the open seat's failed preparation reaches the author beside the choice to finish"
    for decision in ("first", "after reading"):
        ctx._acceptance_pending_review_choice = "finish"
        ctx._completion_selected = {"action": "finish", "pending_review": "finish",
                                    "rationale": "The owner asked for the number now; the review's verdict will follow."}
        if decision == "first":  # t1 and s1 answered and t2 still runs: their answers reach the author first
            assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
            assert "unresolved seats: 1" in shown[-1] and all(f'"seat_id": "{seat}"' in shown[-1] for seat in ("t1", "s1"))
            assert "Light" in shown[-1] and "may cost" in shown[-1] and "again at $0" not in shown[-1]
            assert f"Reviewer seat t2: {service_gaps('scratch_unavailable')[0]}" in shown[-1]
            assert '"seat_id": "t2"' not in shown[-1] and ctx._acceptance_pending_review_choice == "" and len(sends) == 3
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False, "finished beside it"
    assert len(sends) == 3 and trace["review_decision"]["trigger"] == "pending_finish", "no new paid panel"
    review = _review_axis(trace)
    assert (review["status"], review["author_finish"]) == ("awaiting", "author_finish_pending")
    assert review["acceptance_decision"]["author_disposition"]["rationale"].startswith("The owner asked")
    record_id = review["pending_review"]["record_id"]
    axes = {"execution": {"status": "ok"}, "review": review, "objective": _objective_axis(review)}
    if warning:  # what ``apply_receipt_absent_flag`` adds at the end of a turn with effects and no verification
        _merge_objective_warning(axes["objective"], warning)
    assert completion_status_label({"status": "completed", "outcome_axes": axes}, {}) == "Done with warnings"

    # The running seat answers later; then the task has ended and the owed duty is replayed.
    subject = rr.result_subject(ctx, SimpleNamespace(answer=""), governance_root=ctx.repo_dir, answer="FINAL ANSWER: 2")
    assert rr._collect_running(ctx, "FINAL ANSWER: 2", record_id, subject)["state"] == "settled"
    write_task_result(ctx.drive_root, ctx.task_id, "completed", chat_id=1, outcome_axes=axes)
    assert replay_owed_late_reviews(ctx.drive_root)["settled"] == 1
    marks = [mark for mark in ChronicleStore(ctx.drive_root).active_marks(None) if is_late_review_mark(mark)]
    assert marks, "the late verdict reaches its room either way"
    stored = load_task_result(ctx.drive_root, ctx.task_id)
    objective = stored["outcome_axes"]["objective"]
    assert objective.get("warnings", []) == ([warning] if warning else []), "an independent warning is never cleared"
    events = (ctx.drive_root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    announced = [row for row in map(json.loads, events) if row.get("type") == "review_late_result" and row.get("current_outcome")]
    if late == "PASS":  # the open card reads what this reload reads; a FAIL announces no outcome and keeps the warning
        [event] = announced
        assert (event["task_id"], event["record_id"]) == (ctx.task_id, record_id)
        assert event["current_outcome"]["outcome_phase"] == outcome_phase(stored, {}) == "done"
    else:
        assert announced == []
    if late == "PASS":
        assert completion_status_label(stored, {}) == "Done", \
            "a PASS of exactly the delivered subject resolves the warning it caused; a detail stays a detail"
        resolved = stored["outcome_axes"]["review"]
        assert resolved["status"] == "pass" and resolved["late_verdict"]["record_id"] == record_id
        assert resolved["pending_finish_resolved"]["review"]["author_finish"] == "author_finish_pending"
        assert (objective["status"], objective["source"], objective["review_status"]) == ("pass", "result_review", "pass")
        assert "reason" not in objective, "the author's pending acceptance is history now, kept beside the PASS"
    else:
        assert completion_status_label(stored, {}) == "Done with warnings", "a late FAIL keeps the warning"
        assert stored["outcome_axes"]["review"]["status"] == "awaiting"


@pytest.mark.parametrize("runtime", ["cyber_pro", "pro"])
@pytest.mark.parametrize("adviser", ["running", "settled", "settled_earlier_answer"])
def test_an_advisers_only_result_review_never_stands_for_the_required_floor(tmp_path, monkeypatch, runtime, adviser):
    """#3194: a Cyber Pro advisers-only review of the result (running, settled, or of an earlier answer) is heard by
    its caller and kept, but delivery under a Required root seats the host's counted pool at once: never inherits the
    adviser's roster, never waits on it, never binds its NOT_PERFORMED in place of a review — in Cyber Pro and after
    a switch to Pro. The identical adviser call still collects its own running wave."""
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests.test_review_change_end_to_end import _adviser_pool, _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _adviser_pool(monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    answer, _starts = _pending_then_answering_seat("t2" if adviser == "running" else "-", "invocation-adviser")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    delivered = "FINAL ANSWER: 2"
    ask = dict(subject="result", answer="FINAL ANSWER: 1" if adviser == "settled_earlier_answer" else delivered,
               reviewers=["t2"], reason="a second look only")
    heard = run_review_change(ctx, **ask)
    assert heard["state"] == ("pending" if adviser == "running" else "settled") and heard["aggregate"] == "NOT_PERFORMED"
    assert [send["slot_id"] for send in sends] == ["t2"]

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", runtime)
    trace, shown = {"tool_calls": []}, []
    assert result_review_at_delivery(ctx, delivered, trace, shown.append) is True, "the floor's own PASS is shown first"
    assert sorted(send["slot_id"] for send in sends[1:]) == ["s1", "t1"] and not any(s["reconcile_only"] for s in sends)
    [run] = trace["review_runs"]
    floor = review_ledger.load_record(ctx.drive_root, run["record_id"])
    assert run["record_id"] != heard["record_id"] and run["aggregate_signal"] == "PASS"
    assert (floor["panel"]["chosen_by"], floor["panel"]["seats"]) == ("host", 2)
    assert result_review_at_delivery(ctx, delivered, trace, shown.append) is False and len(sends) == 3

    if adviser == "running":
        assert review_ledger.load_record(ctx.drive_root, heard["record_id"])["state"] == "pending"
        monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
        collected = run_review_change(ctx, **ask)
        assert (collected["record_id"], collected["state"], collected["aggregate"]) == (
            heard["record_id"], "settled", "NOT_PERFORMED")
        assert sends[-1]["slot_id"] == "t2" and sends[-1]["reconcile_only"] is True


def test_answer_text_gap_with_raw_name_byte_stays_utf8_prose():
    """A copy failure quoting a POSIX byte name reads as UTF-8 prose; the structured gap and path stay untouched."""
    from ouroboros.result_material import answer_text

    raw = "/w/fixture-\udcff.txt"
    item = {"path": raw, "kind": "written file", "sha256": "ab", "size": 1,
            "retained_gap": f"its copy could not be retained (OSError: [Errno 28] {raw})"}
    text = answer_text(reply="r", produced={"files": [item], "issues": [f"unreadable {raw}"]}, verification="v")
    text.encode("utf-8")
    assert "no exact copy: " in text and "\\udcff" in text
    assert item["path"] == raw and "\udcff" in item["retained_gap"]


def test_result_subject_states_ordinary_copy_failure_for_byte_named_material(tmp_path, monkeypatch):
    """A controlled ordinary OSError while retaining one synthetic material reaches the real subject reader as
    reversible UTF-8 prose; the structured gap, path and name_status keep their original bytes."""
    import hashlib
    import json as _json

    from ouroboros import artifacts, result_material
    from ouroboros.tools import review_result as rr

    ctx = _floor_ctx(tmp_path, monkeypatch)
    raw = str(tmp_path / "work" / "report-\udcff.txt")  # a POSIX byte name carried only in memory
    item = {"path": raw, "kind": "written file", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}

    def refuse(*_args, **_kwargs):
        raise OSError(f"No space left on device: {raw}")

    monkeypatch.setattr(artifacts, "copy_artifact_file", refuse)
    item.update(result_material._retained_copy(ctx.drive_root, ctx.task_id, item, None))
    gap = item["retained_gap"]
    assert "retained" not in item and gap.startswith("its copy could not be retained (OSError: No space left on device: ")
    assert "\udcff" in gap  # the structured field keeps the byte

    produced = {"files": [item], "effects": [], "issues": [], "observed": [], "workspace": ""}
    subject = rr.result_subject(ctx, SimpleNamespace(answer="reply"), governance_root=ctx.repo_dir, produced=produced)
    subject.diff_text.encode("utf-8")  # hashed and retained as UTF-8
    assert hashlib.sha256(subject.diff_text.encode("utf-8")).hexdigest() == subject.diff_sha
    [line] = [row for row in subject.diff_text.splitlines() if "no exact copy:" in row]
    literal = line.split("no exact copy: ", 1)[1].rsplit(")", 1)[0]
    assert _json.loads(literal) == gap  # the prose is the gap exactly, as a JSON string
    assert subject.name_status == (("M", raw),) and item["path"] == raw and item["retained_gap"] == gap


def _native_write(ctx, tool, args):
    """One ordinary native writer call as the loop runs and records it, with nothing replaced: the registry's own
    dispatch behind its real gates, and the trace row the result review reads, carrying the producer's own typed
    receipt (``tool_result_meta``)."""
    import pathlib

    from ouroboros import loop_tool_execution as execution
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    trace = ctx._execution_trace = getattr(ctx, "_execution_trace", None) or {"tool_calls": []}
    call = {"id": f"call-{len(trace['tool_calls'])}", "function": {"name": tool, "arguments": json.dumps(args)}}
    row = execution._execute_single_tool(registry, call, pathlib.Path(ctx.drive_root) / "logs", ctx.task_id)
    execution.process_tool_results([row], [], trace, lambda *_a, **_kw: None, registry)
    return trace["tool_calls"][-1]


@pytest.mark.parametrize("entry", ["explicit", "delivery"])
def test_a_report_this_task_created_on_its_result_shelf_reaches_its_delivery_review(tmp_path, monkeypatch, entry):
    """#4314: an ordinary report written on ``artifact_store`` reaches explicit ``review_change(subject='result')``
    and Required ``result_review_at_delivery``, each in its own context, with exact text, full 64-hex SHA-256 and an
    immutable retained copy. All four native writers edit that one report, its own; the ordinary ``draft.md`` the
    task created beside it is included and an untouched neighbor stays out."""
    import hashlib
    import pathlib

    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools.review_result import _retained_subject_text, produced_material, result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    shelf = task_artifact_dir_path(ctx.drive_root, ctx.task_id, create=True).resolve()
    (shelf / "untouched_neighbor.md").write_text("UNTOUCHED NEIGHBOR\n", encoding="utf-8")

    def report(tool, **args):
        row = _native_write(ctx, tool, {"root": "artifact_store", **args})
        assert row["is_error"] is False, row
        return row["tool_result_meta"]

    first = "# Findings\n\n1. the first\n2. the second\n"
    assert report("write_file", path="report.md", content=first) == {
        "resolved_root": str(shelf), "changed_paths": ["report.md"], "logical_root": "artifact_store",
        "changed_paths_created": [0], "changed_versions": ["sha256:" + hashlib.sha256(first.encode()).hexdigest()]}
    assert report("edit_text", path="report.md", old_str="the second",
                  new_str="the second, checked")["changed_paths"] == ["report.md"]
    assert report("apply_patch", patch=(
        "*** Update File: report.md\n-1. the first\n+1. the first, confirmed\n"
        "*** Add File: draft.md\n+a draft the task wrote as its result\n"))["logical_root"] == "artifact_store"
    appended = report("write_file", path="report.md", content="3. the third\n", mode="append")
    assert len(appended["changed_versions"][0].split(":")) == 5, appended  # an append's witness is file metadata
    batch = report("edit_batch", edits=[{"path": "report.md", "old_str": "the third", "new_str": "the third, added"}])
    assert len(batch["changed_versions"][0]) == 71, batch  # "sha256:" and the full 64-hex digest
    final = "# Findings\n\n1. the first, confirmed\n2. the second, checked\n3. the third, added\n"
    assert report("write_file", path="report.md", content=final)["operation_outcome"] == "completed_no_effect"

    material = produced_material(ctx)
    listed = {pathlib.Path(item["path"]).name: item for item in material["files"]}
    assert set(listed) == {"report.md", "draft.md"}, (material["files"], material["issues"])
    assert "UNTOUCHED NEIGHBOR" not in json.dumps(material), material

    trace = ctx._execution_trace
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))  # the review model alone is a stand-in
    if entry == "explicit":
        explicit = run_review_change(ctx, subject="result", answer="The report is report.md.")
        assert explicit["aggregate"] == "PASS" and len(sends) == 3
        record_id = explicit["record_id"]
    else:
        assert result_review_at_delivery(ctx, "The report is report.md.", trace, lambda _text: None) is True
        assert trace["review_decision"]["trigger"] == "observed_production" and len(sends) == 3
        record_id = trace["review_runs"][-1]["record_id"]

    record = review_ledger.load_record(review_ledger.ledger_root(ctx), record_id)
    subject_text = _retained_subject_text(ctx, record["subject"]["diff_sha"])
    item, copy = listed["report.md"], pathlib.Path(listed["report.md"]["retained"])
    assert item["sha256"] == hashlib.sha256(final.encode()).hexdigest() == hashlib.sha256(copy.read_bytes()).hexdigest()
    assert f"sha256 {item['sha256']}" in subject_text and f"exact copy: {copy}" in subject_text
    assert "3. the third, added" in subject_text and "a draft the task wrote as its result" in subject_text
    assert "UNTOUCHED NEIGHBOR" not in subject_text

    later = final + "4. a fourth, added after the review\n"
    report("write_file", path="report.md", content=later)
    assert copy.read_text(encoding="utf-8") == final, "the reviewed copy never follows the live path"
    assert "4. a fourth" not in _retained_subject_text(ctx, record["subject"]["diff_sha"]), "the frozen subject stands"
    relisted = {pathlib.Path(i["path"]).name: i for i in produced_material(ctx)["files"]}["report.md"]
    later_copy = pathlib.Path(relisted["retained"])
    assert relisted["sha256"] == hashlib.sha256(later.encode()).hexdigest() == hashlib.sha256(later_copy.read_bytes()).hexdigest()
    assert later_copy != copy


def test_shelf_provenance_and_versions_are_read_from_inert_receipts(tmp_path):
    """Pure checks over inert receipt dicts and string labels: shelf provenance, scratch/input/recovery exclusion,
    folderless workspace provenance, an origin left unsettled, exact 64-hex sha256 vs 5-part append metadata
    verification, registration mismatch, a later registration confirmed by structured facts alone, and an inert
    user_files capture-failure receipt."""
    import hashlib
    import os
    from types import SimpleNamespace

    from ouroboros.outcomes import reviewable_effect_projection, write_logical_root
    from ouroboros.result_material import (
        _collect_trace_evidence,
        _later_registered_source,
        _output_registration,
        _registration_mismatch,
        _shelf_versions,
        _source_origin,
        _unread_target,
        _verify_version,
        _written_paths,
    )
    from ouroboros.tools.git_repo_edit import version_witness

    shelf = (tmp_path / "shelf").resolve()
    scratch = (tmp_path / "task_drive").resolve()
    shelf.mkdir()
    h1, h2, h3, h4, h5 = (ch * 64 for ch in "12345")

    def receipt(paths, *, created=(), versions=(), root="artifact_store", omitted=0, base=shelf,
                is_error=False, args_root=True, result="OK"):
        return {"tool": "write_file", "args": {"root": root} if args_root else {}, "is_error": is_error,
                "status": "error" if is_error else "ok", "result": result,
                "tool_result_meta": {"resolved_root": str(base), "logical_root": root, "changed_paths": list(paths),
                                     "changed_paths_created": list(created), "changed_versions": list(versions),
                                     **({"changed_paths_omitted": omitted} if omitted else {})}}

    calls = [receipt(["report.md"], created=[0], versions=[f"sha256:{h1}"]),
             receipt(["note.md"], created=[0], versions=[f"sha256:{h2}"]),
             receipt(["report.md", "registered.md", "neighbour.md"], versions=[f"sha256:{h3}", f"sha256:{h4}"]),
             receipt(["partial.md"], created=[0], versions=[""]),
             receipt(["attachments/brief.md", ".artifact_manifest.json"], created=[0, 1]),
             receipt(["other.md"], created=[0], versions=[f"sha256:{h5}"], root="task_drive", args_root=False),
             receipt(["unnamed.md"], omitted=2)]
    ctx = SimpleNamespace(_execution_trace={"tool_calls": calls})
    effects = [{"tool": "write_file", "index": index} for index in range(len(calls))]
    latest, gaps = _shelf_versions(ctx, effects, shelf, {"registered.md"})
    assert latest == {"report.md": f"sha256:{h3}", "note.md": f"sha256:{h2}",
                      "registered.md": f"sha256:{h4}", "partial.md": ""}, latest
    text = " ".join(gaps)
    for named in ("artifact_store:neighbour.md", "artifact_store:attachments/brief.md",
                  "artifact_store:.artifact_manifest.json", "artifact_store:unnamed.md"):
        assert named in text, (named, text)
    assert "2 more path(s) under artifact_store" in text and "other.md" not in text, text
    assert write_logical_root(calls[5]["args"], calls[5]["tool_result_meta"]) == "task_drive"
    assert reviewable_effect_projection({"tool_calls": [calls[5]]}, observed_only=True) == []

    # Work without a folder: a capture of the default folder is this task's result only at the version the capture of
    # its latest write there recorded in that write's own receipt, whichever native writer made it. A receipt without
    # that fact (its capture failed, or its digest is incomplete) names the path and no version; a scratch receipt is
    # private whatever it carries, and takes the path back from an earlier workspace write.
    row = {"path": str(shelf / "copy.md")}
    adjacent, edited, uncaptured = (str(scratch / name) for name in ("adjacent.md", "edited.md", "uncaptured.md"))

    def workspace(tool, paths, versions=(), failed=False):
        call = receipt(paths, versions=versions, root="active_workspace", base=scratch, is_error=failed)
        del call["tool_result_meta"]["logical_root"]  # as its writer publishes it: the workspace is the unnamed root
        return {**call, "tool": tool}

    folderless_ctx = SimpleNamespace(_execution_trace={"tool_calls": [
        workspace("write_file", ["adjacent.md", "retaken.md"], [f"sha256:{h1}", f"sha256:{h1}"]),
        workspace("edit_text", ["adjacent.md"], [f"sha256:{h2}"]),
        workspace("edit_batch", ["adjacent.md", "edited.md"], [f"sha256:{h3}", f"sha256:{h4}"]),
        workspace("apply_patch", ["adjacent.md", "uncaptured.md"], [f"sha256:{h5}"], failed=True),  # partly applied
        workspace("write_file", ["short.md"], [f"sha256:{h1[:16]}"]),
        receipt(["private.md", "retaken.md"], versions=[f"sha256:{h1}", f"sha256:{h1}"], root="task_drive",
                base=scratch, args_root=False)]})
    traced = _collect_trace_evidence(folderless_ctx, scratch=scratch)  # what produced_material reads of that folder
    allowed = {key: ver for key, (ver, _pos, where) in traced.items() if ver is not None and where == "active_workspace"}
    positions = {key: pos for key, (_ver, pos, _where) in traced.items()}
    assert allowed == {adjacent: h5, edited: h4, uncaptured: "", str(scratch / "short.md"): ""}, allowed
    assert (positions[adjacent], positions[edited], positions[str(scratch / "retaken.md")]) == (3, 2, 5), positions
    # After a shelf edit (trace position 2 here) that original is never measured: the registration is the newer one
    # only if that path's own latest receipt recorded exactly its version, later, though the call failed elsewhere.
    newer = {"sha256": h5, "size": 5}
    assert _later_registered_source(2, newer, recorded=(allowed[adjacent], positions[adjacent])) == newer
    for recorded in ((h5, 2), (h4, 3), ("", 3), (allowed.get("absent", ""), positions.get("absent", -1))):
        assert _later_registered_source(2, newer, recorded=recorded) is None
    assert _source_origin(adjacent, shelf=shelf, scratch=scratch, allowed_sources=allowed, version=h5) == ""
    for path, version in ((adjacent, h1), (edited, h1), (uncaptured, h5), (adjacent, "")):
        assert "not the one the capture of its latest default-folder write recorded" in _source_origin(
            path, shelf=shelf, scratch=scratch, allowed_sources=allowed, version=version), (path, version)
    assert _output_registration({"kind": "user_file", "immutable": True, "sha256": h1, "size": 5,
                                 "source_path": "/elsewhere/report.md"}, row, shelf=shelf, scratch=scratch)
    assert _output_registration({"kind": "process_output", "sha256": h1, "size": 5,
                                 "source_path": "/elsewhere/out.csv"}, row, shelf=shelf, scratch=scratch)
    for decl_kind in ("process_output", "process_output_directory", "process_output_directory_manifest"):
        assert _output_registration({"kind": decl_kind, "sha256": h1, "size": 5,
                                     "source_path": str(scratch / "declared.out")}, row, shelf=shelf, scratch=scratch)
    assert _output_registration({"kind": "user_file", "sha256": h5, "size": 5, "source_path": adjacent},
                                row, shelf=shelf, scratch=scratch, allowed_sources=allowed)
    for rejected in (
        {"kind": "user_file", "sha256": h1[:16], "size": 5, "source_path": "/elsewhere/report.md"},
        {"kind": "user_file", "size": 5, "source_path": "/elsewhere/report.md"},
        {"kind": "task_artifact", "immutable": True, "sha256": h1, "size": 5},
        {"kind": "user_file", "sha256": h1, "size": 5, "source_path": str(scratch / "private.md")},
        {"kind": "user_file", "sha256": h1, "size": 5, "source_path": adjacent},
        {"kind": "user_file", "sha256": h1, "size": 5, "source_path": edited},
        {"kind": "user_file", "sha256": h5, "size": 5, "source_path": uncaptured},
        {"kind": "user_file", "sha256": h1, "size": 5, "source_path": str(scratch / "retaken.md")},
        {"kind": "user_file", "sha256": h1, "size": 5, "source_path": str(scratch / "prior_auto.md")},
        {"kind": "user_file", "sha256": h1, "size": 5, "source_path": str(shelf / "attachments" / "brief.md")},
        {"kind": "delete_recovery", "immutable": True, "sha256": h1, "size": 5, "source_path": str(shelf / "copy.md")},
    ):
        assert not _output_registration(rejected, row, shelf=shelf, scratch=scratch, allowed_sources=allowed), rejected
    # A known private source is excluded outright; where the boundary or the provenance inside it could not be
    # established, a source that may be private is the named reason instead, and it admits no registration.
    private, why = str(scratch / "private.md"), "this task's work folder could not be determined (OSError)"
    assert _source_origin(private, shelf=shelf, scratch=scratch) == "private"
    assert _source_origin(private, shelf=shelf, scratch=scratch, unsettled=why) == why
    assert _source_origin("/elsewhere/report.md", shelf=shelf, scratch=scratch, unsettled=why) == ""
    assert _source_origin("/elsewhere/report.md", shelf=shelf, unsettled=why) == why, "no boundary: it may be private"
    assert _source_origin(str(shelf / "attachments" / "brief.md"), shelf=shelf, unsettled=why) == "private"
    assert not _output_registration({"kind": "user_file", "sha256": h1, "size": 5, "source_path": private},
                                    row, shelf=shelf, scratch=scratch, unsettled=why)
    # An observed write's own target is judged by its folder alone: in an ordinary folder it is read as before; in
    # the scratch, the default folder of work without one, only its listed capture stands for it, so the missing
    # fact is named and the live file stays unread, a default-folder write's too.
    assert _unread_target("write_file", "/elsewhere/report.md", scratch, "") == ""
    assert _unread_target("write_file", "/elsewhere/report.md", scratch, why) == "", "its boundary is known"
    in_scratch = _unread_target("write_file", str(scratch / "adjacent.md"), scratch, "")
    assert "no listed capture of that write" in in_scratch and "the live file is not read" in in_scratch, in_scratch
    assert why in _unread_target("write_file", private, scratch, why)
    assert why in _unread_target("write_file", "/elsewhere/report.md", None, why), "no boundary: it may be private"
    # A missing source path is an ordinary metadata gap: an ordinary mutable copy that names none admits no shelf
    # edit by its registration, while an explicit delivery needs none (nor do directly registered bytes, unasked).
    bare = {"kind": "user_file", "sha256": h1, "size": 5}
    assert _source_origin(None, shelf=shelf, scratch=scratch) == ""
    assert "names no source path" in _source_origin("", shelf=shelf, scratch=scratch, required=True)
    for kind in ("user_file", "process_output"):
        assert not _output_registration({**bare, "kind": kind}, row, shelf=shelf, scratch=scratch), kind
    assert _output_registration({**bare, "immutable": True}, row, shelf=shelf, scratch=scratch)

    assert _verify_version(f"sha256:{h1}", {"sha256": h1, "size": 3}, None) == ("sha256", "")
    for bad in (f"sha256:{h1[:16]}", f"sha256:{h2}", ""):
        assert _verify_version(bad, {"sha256": h1, "size": 3}, None)[0] == ""
    assert _registration_mismatch({"sha256": h1, "size": 3}, {"sha256": h1, "size": 3}) == ""
    assert "sha256 mismatch" in _registration_mismatch({"sha256": h1, "size": 3}, {"sha256": h2, "size": 3})
    assert "size mismatch" in _registration_mismatch({"sha256": h1, "size": 3}, {"sha256": h1, "size": 4})

    sample = shelf / "append.txt"
    sample.write_bytes(b"abc")
    sample_id = {"sha256": hashlib.sha256(b"abc").hexdigest(), "size": 3}
    stat_witness = version_witness(target=sample)
    assert stat_witness.startswith("stat:") and len(stat_witness.split(":")) == 5
    with sample.open("rb") as fh:
        assert _verify_version(stat_witness, sample_id, fh) == ("metadata", "")
        info = os.fstat(fh.fileno())
        assert _verify_version(f"stat:{info.st_size}:{info.st_mtime_ns}", sample_id, fh)[0] == ""
        assert _verify_version("stat:0:0:3:1", sample_id, fh)[0] == ""
        assert _verify_version(stat_witness, {**sample_id, "size": 99}, fh)[0] == ""
    assert _verify_version(stat_witness, sample_id, None)[0] == ""

    uf_call = receipt(["missed.md"], root="user_files", base=tmp_path / "inert_user", is_error=True)
    uf_ctx = SimpleNamespace(_execution_trace={"tool_calls": [uf_call]})
    paths, uf_gap = _written_paths(uf_ctx, tmp_path, "task-inert", {"tool": "write_file", "index": 0, "args": {}}, shelf)
    assert paths == [] and "missed.md" in uf_gap and "user_files" in uf_gap, uf_gap

    # A registration follows a shelf write only by structured per-file capture digests collected in one pass over
    # native write receipts (ordinary workspace, user_files, partial batch). Tool text, arguments or a shared flag
    # confirm nothing, and live files are never measured here.
    work = (tmp_path / "inert_work").resolve()
    words = "Retained file outputs: report.md (artifact_store:report.md, 3 bytes)"
    later_ctx = SimpleNamespace(_execution_trace={"tool_calls": [
        calls[0],
        receipt(["report.md"], versions=[f"sha256:{h1}"], root="active_workspace", base=work),
        receipt(["elsewhere.md"], root="active_workspace", base=work, result=words),
        receipt(["report.md", "other.md"], versions=[f"sha256:{h2}", ""], root="user_files", base=work, is_error=True),
    ]})
    captures = _collect_trace_evidence(later_ctx, shelf, scratch)
    version = {"sha256": h2, "size": 3}
    rec = captures[str(work / "report.md")]
    assert rec[:2] == (h2, 3), rec  # independent of neighbor "other.md" failure in same batch
    assert captures[str(work / "other.md")][:2] == ("", 3)
    assert _later_registered_source(0, version, recorded=rec[:2]) == version
    assert _later_registered_source(3, version, recorded=rec[:2]) is None, "not strictly later"
    assert _later_registered_source(0, {"sha256": h1, "size": 3}, recorded=rec[:2]) is None, "stale digest"
    assert _later_registered_source(0, {"sha256": h1, "size": 3}, recorded=("", 2)) is None, "text proves nothing"


@pytest.mark.parametrize("folder", ["ordinary", "folderless"])
def test_an_edit_of_its_own_registered_report_wins_and_a_newer_registration_is_not_lost(tmp_path, monkeypatch, folder):
    """An ordinary report written in an ordinary folder, or in the default folder of work without one (the task's own
    scratch), is registered by its automatic capture (v1). The task's intentional edit of that report on its shelf
    wins (v2) without listing the stale original beside it, and a later write of the original, registered again (v3),
    is not lost: its typed receipt and its already-measured capture digest confirm it uniformly across folders.
    Every ordinary writer then edits the report where it lies (append, edit_text, edit_batch, apply_patch), and
    each time the one listed report holds exactly what that write left: the copy its own capture retained."""
    import hashlib
    import pathlib

    from ouroboros.result_material import produced_material
    from ouroboros.tools.registry import ToolContext

    base = _floor_ctx(tmp_path, monkeypatch)
    plain = tmp_path / "plain"
    plain.mkdir()
    where = ({"workspace_root": plain, "workspace_mode": "external"} if folder == "ordinary" else
             {"task_metadata": {"resource_intent": {"kind": "explicit_none"}}})  # no folder: its scratch is the default
    ctx = ToolContext(repo_dir=base.repo_dir, system_repo_dir=base.repo_dir, drive_root=base.drive_root,
                      task_id="task-shelf-flow", **where)

    def listed_after(tool, text, **args):  # the one report.md the material lists after this call holds exactly TEXT
        call, digest = _native_write(ctx, tool, args), hashlib.sha256(text.encode()).hexdigest()
        assert call["is_error"] is False, call
        if args.get("root") != "artifact_store":  # unified: every folder records the capture's already-measured digest
            assert call["tool_result_meta"].get("changed_versions") == [f"sha256:{digest}"], call
        material = produced_material(ctx)
        assert not [gap for gap in material["issues"] if "report.md" in gap], material["issues"]
        [row] = [item for item in material["files"] if pathlib.Path(item["path"]).name == "report.md"]
        assert row["sha256"] == digest, material

    listed_after("write_file", "report v1\n", path="report.md", content="report v1\n")
    listed_after("edit_text", "report v2\n", root="artifact_store", path="report.md", old_str="v1", new_str="v2")
    listed_after("write_file", "report v3\n", path="report.md", content="report v3\n")
    listed_after("write_file", "report v3\nappended\n", path="report.md", content="appended\n", mode="append")
    listed_after("edit_text", "report v4\nappended\n", path="report.md", old_str="v3", new_str="v4")
    listed_after("edit_batch", "report v5\nappended\n", edits=[{"path": "report.md", "old_str": "v4", "new_str": "v5"}])
    listed_after("apply_patch", "report v6\nappended\n", patch="*** Update File: report.md\n-report v5\n+report v6\n")


def test_declared_process_and_directory_outputs_from_scratch_enter_review_without_reading_live_scratch(tmp_path, monkeypatch):
    """Explicitly declared process_output and directory/manifest captures sourced from task_drive (scratch) enter
    result review via their verified registered copies without reading live scratch, even for deduplication. Private
    scratch copies, input attachments and store bookkeeping stay excluded; inert receipts and registrations check them
    (``test_shelf_provenance_and_versions_are_read_from_inert_receipts``)."""
    import hashlib
    import pathlib

    from ouroboros import result_material
    from ouroboros.artifact_directories import copy_directory_to_task_artifacts
    from ouroboros.artifacts import copy_file_to_task_artifacts
    from ouroboros.tool_access import resource_root_path
    from ouroboros.tools.registry import ToolContext

    base = _floor_ctx(tmp_path, monkeypatch)
    ctx = ToolContext(repo_dir=base.repo_dir, system_repo_dir=base.repo_dir, drive_root=base.drive_root,
                      task_id="task-scratch-declared",
                      task_metadata={"resource_intent": {"kind": "explicit_none"}})
    scratch = resource_root_path(ctx, "task_drive").resolve()
    scratch.mkdir(parents=True, exist_ok=True)

    csv_path = scratch / "summary.csv"
    csv_body = "region,total\nnorth,42\n"
    csv_path.write_bytes(csv_body.encode("utf-8"))  # exact UTF-8/LF bytes on every OS
    csv_rec = copy_file_to_task_artifacts(ctx, csv_path, kind="process_output")
    assert csv_rec and csv_rec["kind"] == "process_output"

    out_dir = scratch / "tables"
    out_dir.mkdir()
    (out_dir / "q1.txt").write_bytes(b"quarter one\n")
    dir_recs = copy_directory_to_task_artifacts(ctx, out_dir, kind="process_output_directory")
    assert {r["kind"] for r in dir_recs} == {"process_output_directory", "process_output_directory_manifest"}

    # Mutate live scratch files after registration; live scratch must never be opened or read.
    csv_path.write_bytes(b"MUTATED LIVE SCRATCH\n")
    (out_dir / "q1.txt").write_bytes(b"MUTATED LIVE DIR\n")

    read_paths: list[str] = []
    real_identity = result_material._file_identity

    def spy_identity(path, handle=None):
        if handle is None:
            read_paths.append(str(pathlib.Path(path).resolve(strict=False)))
        return real_identity(path, handle)

    monkeypatch.setattr(result_material, "_file_identity", spy_identity)

    material = result_material.produced_material(ctx)
    assert material["issues"] == [], material["issues"]
    by_name = {pathlib.Path(item["path"]).name: item for item in material["files"]}
    expected_names = {csv_rec["name"], *(r["name"] for r in dir_recs)}
    assert set(by_name) == expected_names, by_name
    assert by_name[csv_rec["name"]]["sha256"] == hashlib.sha256(csv_body.encode("utf-8")).hexdigest()
    assert all("source_handles" in item["retained"] for item in by_name.values())
    assert not any(pathlib.Path(p).is_relative_to(scratch) for p in read_paths), read_paths
    serialized = json.dumps(material)
    for excluded in ("MUTATED LIVE SCRATCH", "MUTATED LIVE DIR"):
        assert excluded not in serialized, excluded


@pytest.mark.parametrize("entry", ["explicit", "delivery"])
def test_a_report_declared_as_a_command_output_in_task_drive_reaches_its_review(tmp_path, monkeypatch, entry):
    """#4314: an ordinary permitted command, ``run_command(cwd='task_drive', outputs=['summary.md'])``, captures the
    report this task keeps in its own scratch; explicit ``review_change(subject='result')`` and Required
    ``result_review_at_delivery`` read its exact text and full SHA-256 from that registered copy. Tool rules and the
    Safety reading run unreplaced (``whoami``, one of its allowed subjects on every OS, never opens the report); only
    the review model is a stand-in. An inert receipt of a shelf write recording another version or a deletion, which
    nothing orders against the registration, leaves the registered report listed beside a named gap."""
    import hashlib
    import pathlib

    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tool_access import resource_root_path
    from ouroboros.tools.review_result import _retained_subject_text, produced_material, result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    scratch = resource_root_path(ctx, "task_drive")
    scratch.mkdir(parents=True, exist_ok=True)
    body = "# Summary\n\n1. The first finding.\n2. The second finding, checked.\n"
    (scratch / "summary.md").write_bytes(body.encode("utf-8"))  # exact UTF-8/LF bytes on every OS
    call = _native_write(ctx, "run_command", {"cmd": ["whoami"], "cwd": "task_drive", "outputs": ["summary.md"]})
    assert call["is_error"] is False and call["tool_result_meta"].get("artifact_registered") is True, call
    digest, shelf = hashlib.sha256(body.encode("utf-8")).hexdigest(), task_artifact_dir_path(ctx.drive_root, ctx.task_id).resolve()
    [item] = [row for row in produced_material(ctx)["files"] if pathlib.Path(row["path"]).name == "summary.md"]
    copy = pathlib.Path(item["retained"])
    assert (item["kind"], item["sha256"], pathlib.Path(item["path"]).parent) == ("artifact", digest, shelf), item
    assert copy.read_bytes() == body.encode("utf-8") and "source_handles" in copy.parts

    trace = ctx._execution_trace
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))  # the review model alone is a stand-in
    if entry == "explicit":
        explicit = run_review_change(ctx, subject="result", answer="The summary is summary.md.")
        assert explicit["aggregate"] == "PASS" and len(sends) == 3
        record_id = explicit["record_id"]
    else:
        assert result_review_at_delivery(ctx, "The summary is summary.md.", trace, lambda _text: None) is True
        assert trace["review_decision"]["trigger"] == "observed_production" and len(sends) == 3
        record_id = trace["review_runs"][-1]["record_id"]
    record = review_ledger.load_record(review_ledger.ledger_root(ctx), record_id)
    subject_text = _retained_subject_text(ctx, record["subject"]["diff_sha"])
    assert f"sha256 {digest}" in subject_text and f"exact copy: {copy}" in subject_text
    assert "2. The second finding, checked." in subject_text

    for witness in ("sha256:" + "0" * 64, "deleted"):  # inert receipts only: no write or deletion happens
        trace["tool_calls"].append({"tool": "apply_patch", "args": {"root": "artifact_store"}, "is_error": False,
                                    "status": "ok", "result": "OK", "tool_result_meta": {
                                        "resolved_root": str(shelf), "logical_root": "artifact_store",
                                        "changed_paths": ["summary.md"], "changed_versions": [witness]}})
        material = produced_material(ctx)
        assert [row["sha256"] for row in material["files"] if pathlib.Path(row["path"]).name == "summary.md"] == [digest]
        assert any(gap.startswith("artifact_store:summary.md: listed at its registered version")
                   for gap in material["issues"]), (witness, material["issues"])


def test_case_variants_correlate_on_case_insensitive_volume_without_conflating_distinct_entries(tmp_path, monkeypatch):
    """Case variants of one physical shelf entry (Report.md -> report.md) correlate cleanly when their filesystem
    identities match, while distinct files with differing case on case-sensitive volumes are never conflated."""
    import hashlib
    import os
    import pathlib

    from ouroboros import result_material
    from ouroboros.artifacts import task_artifact_dir_path

    shelf = (tmp_path / "case_shelf").resolve()
    shelf.mkdir()
    h1, h2 = "a" * 64, "b" * 64
    calls = [
        {"tool": "write_file", "args": {"root": "artifact_store"}, "is_error": False,
         "tool_result_meta": {"resolved_root": str(shelf), "logical_root": "artifact_store",
                              "changed_paths": ["Report.md"], "changed_paths_created": [0],
                              "changed_versions": [f"sha256:{h1}"]}},
        {"tool": "edit_text", "args": {"root": "artifact_store"}, "is_error": False,
         "tool_result_meta": {"resolved_root": str(shelf), "logical_root": "artifact_store",
                              "changed_paths": ["report.md"], "changed_versions": [f"sha256:{h2}"]}},
    ]
    ctx = SimpleNamespace(_execution_trace={"tool_calls": calls})
    effects = [{"tool": calls[0]["tool"], "index": 0}, {"tool": calls[1]["tool"], "index": 1}]

    with monkeypatch.context() as mp:
        # Same physical inode (case-insensitive volume): Report.md -> report.md updates the one owned entry.
        mp.setattr(result_material, "_confined_entry_identity", lambda _s, _rel: ("ok", (1, 42)))
        latest_ci, gaps_ci = result_material._shelf_versions(ctx, effects, shelf, set())
        assert latest_ci == {"Report.md": f"sha256:{h2}"} and gaps_ci == [], (latest_ci, gaps_ci)

        # Distinct physical inodes (case-sensitive volume): report.md stays a separate unowned neighbor gap.
        identities = {"Report.md": ("ok", (1, 42)), "report.md": ("ok", (1, 99))}
        mp.setattr(result_material, "_confined_entry_identity", lambda _s, rel: identities.get(rel, ("missing", None)))
        latest_cs, gaps_cs = result_material._shelf_versions(ctx, effects, shelf, set())
        assert latest_cs == {"Report.md": f"sha256:{h1}"}, latest_cs
        assert len(gaps_cs) == 1 and "artifact_store:report.md" in gaps_cs[0], gaps_cs

    # Live check on the affected file itself when this volume maps Report.md and report.md to one inode.
    live_ctx = _floor_ctx(tmp_path / "live_case", monkeypatch)
    assert _native_write(live_ctx, "write_file", {
        "root": "artifact_store", "path": "Report.md", "content": "Section 1\n",
    })["is_error"] is False
    live_shelf = task_artifact_dir_path(live_ctx.drive_root, live_ctx.task_id).resolve()
    try:
        same_live = ((os.lstat(live_shelf / "Report.md").st_dev, os.lstat(live_shelf / "Report.md").st_ino)
                     == (os.lstat(live_shelf / "report.md").st_dev, os.lstat(live_shelf / "report.md").st_ino))
    except FileNotFoundError:
        same_live = False
    if same_live:
        assert _native_write(live_ctx, "edit_text", {
            "root": "artifact_store", "path": "report.md", "old_str": "Section 1", "new_str": "Section 1 updated",
        })["is_error"] is False
        material = result_material.produced_material(live_ctx)
        assert material["issues"] == [], material["issues"]
        [row] = [item for item in material["files"] if pathlib.Path(item["path"]).parent.resolve() == live_shelf]
        assert row["sha256"] == hashlib.sha256(b"Section 1 updated\n").hexdigest()


def test_non_repo_write_file_batch_preserves_receipts_from_item_outcomes(tmp_path, monkeypatch):
    """#4354: non-repo ``write_file`` batches preserve failure and partial receipts from
    per-item outcomes rather than scanning warning prefixes in display text."""
    import hashlib
    import pathlib

    from ouroboros.artifacts import copy_file_to_task_artifacts, task_artifact_dir_path
    from ouroboros.tools import core as core_tools

    ctx = _floor_ctx(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.delenv("OUROBOROS_BOOT_RUNTIME_MODE", raising=False)
    shelf = task_artifact_dir_path(ctx.drive_root, ctx.task_id, create=True).resolve()

    # Mixed unchanged + shrink-rejected ordinary documents on artifact_store:
    # the batch fails (never collapses into completed_no_effect) and keeps unchanged_paths.
    notes_body = "notes line\n"
    long_summary = "Summary finding.\n" * 20
    (shelf / "notes.md").write_bytes(notes_body.encode("utf-8"))
    (shelf / "summary.md").write_bytes(long_summary.encode("utf-8"))

    unchanged_and_rejected = _native_write(ctx, "write_file", {
        "root": "artifact_store",
        "files": [
            {"path": "notes.md", "content": notes_body},
            {"path": "summary.md", "content": "short\n"},
        ],
    })
    assert unchanged_and_rejected["is_error"] is True, unchanged_and_rejected
    assert unchanged_and_rejected["result"].startswith("⚠️ WRITE_FILE_BATCH_PARTIAL_FAILURE"), unchanged_and_rejected
    assert "WRITE_BLOCKED" in unchanged_and_rejected["result"], unchanged_and_rejected
    assert (shelf / "summary.md").read_bytes() == long_summary.encode("utf-8")
    shelf_meta = unchanged_and_rejected["tool_result_meta"]
    assert shelf_meta.get("operation_outcome") != "completed_no_effect", shelf_meta
    assert shelf_meta.get("resolved_root") == str(shelf), shelf_meta
    assert shelf_meta.get("logical_root") == "artifact_store", shelf_meta
    assert shelf_meta.get("changed_paths") == [], shelf_meta
    assert shelf_meta.get("unchanged_paths") == ["notes.md"], shelf_meta

    # user_files batch under a deterministic temporary root: first item's capture fails and
    # second succeeds -> failure stands and receipts keep both landed paths and the second digest.
    user_root = (tmp_path / "user_files").resolve()
    user_root.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(user_root))
    monkeypatch.delenv("OUROBOROS_DELIVERABLES_ROOT", raising=False)

    first_body, second_body = "first document\n", "second document\n"
    sha_second = "sha256:" + hashlib.sha256(second_body.encode("utf-8")).hexdigest()

    def flaky_capture(call_ctx, target, *, kind="user_file"):
        if pathlib.Path(target).name == "first.md":
            raise OSError("fixture: first capture failed")
        return copy_file_to_task_artifacts(call_ctx, target, kind=kind)

    with monkeypatch.context() as mp:
        mp.setattr(core_tools, "copy_file_to_task_artifacts", flaky_capture)
        capture_partial = _native_write(ctx, "write_file", {
            "root": "user_files",
            "files": [
                {"path": "notes/first.md", "content": first_body},
                {"path": "notes/second.md", "content": second_body},
            ],
        })
    assert capture_partial["is_error"] is True, capture_partial
    assert capture_partial["result"].startswith("⚠️ WRITE_FILE_BATCH_PARTIAL_FAILURE"), capture_partial
    assert "ARTIFACT_OUTPUT_ERROR" in capture_partial["result"] and "ARTIFACT_OUTPUTS:" in capture_partial["result"]
    assert (user_root / "notes" / "first.md").read_bytes() == first_body.encode("utf-8")
    assert (user_root / "notes" / "second.md").read_bytes() == second_body.encode("utf-8")
    user_meta = capture_partial["tool_result_meta"]
    assert user_meta.get("resolved_root") == str(user_root), user_meta
    assert user_meta.get("logical_root") == "user_files", user_meta
    assert user_meta.get("changed_paths") == ["notes/first.md", "notes/second.md"], user_meta
    assert user_meta.get("changed_versions") == ["", sha_second], user_meta


# ------------------------------------------- Required's floor beside a wave that sent nothing, and the deadline reserve

def _presence(ctx):
    ctx.task_metadata = {**dict(getattr(ctx, "task_metadata", None) or {}), "presence_event_identity": "event-1"}
    return ctx


def _deadline_soon(ctx, monkeypatch, seconds=5):
    import datetime

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "60")
    at = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)).isoformat()
    ctx.task_metadata = {**dict(getattr(ctx, "task_metadata", None) or {}), "deadline_at": at}


@pytest.mark.parametrize("presence", [False, True], ids=["root", "presence"])
@pytest.mark.parametrize("entered", ["before_the_request", "while_sending"])
def test_a_presence_required_review_inside_the_deadline_reserve_speaks_and_names_the_reserve(
        tmp_path, monkeypatch, entered, presence):
    """Presence speech still leaves at once (its promise is unchanged), and Required's floor inside the task's
    finalization reserve is no review, for an ordinary root's answer too: read before any request, or met by the
    host's own wave while it was being prepared (``review_change._refuse_deadline_reserve``, the real dispatcher). Either
    way the decision names the reserve, nothing holds the answer, no run is bound beside it as if reviewers had answered
    (the ledger keeps the $0 refusal, never asked again), and the card says there was not enough time."""
    from ouroboros import deadline_utils
    from ouroboros.outcomes import _review_axis, derive_loop_outcome
    from ouroboros.tools.review_result import _result_rows, result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    if presence:
        _presence(ctx)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    if entered == "before_the_request":
        _deadline_soon(ctx, monkeypatch)
    else:
        hit, reads = {"remaining_sec": 4.0, "reserve_sec": 60.0}, []

        def entering(_ctx):  # the delivery's own read is outside the reserve; the wave's read, a moment later, is in
            reads.append(True)
            return None if len(reads) == 1 else dict(hit)

        monkeypatch.setattr(deadline_utils, "review_deadline_reserve_exhausted", entering)
    trace = {"tool_calls": []}
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, lambda text: pytest.fail(text)) is False
    assert sends == [] and not trace.get("review_runs"), trace.get("review_runs")
    decision = trace["review_decision"]
    assert decision["trigger"] == "deadline_reserve" and "finalization reserve" in decision["reason"], decision
    axis = _review_axis(trace)  # the card's review axis carries the reserve's own reason, not a bare skip
    assert axis["status"] == "skipped" and axis["trigger"] == "deadline_reserve" and axis["run_count"] == 0, axis
    assert axis.get("reason") == decision["reason"], axis
    objective = derive_loop_outcome("FINAL ANSWER: 2", {}, trace)["outcome_axes"]["objective"]
    assert "review_skipped_deadline_reserve" in objective["warnings"], objective
    assert "result_review_not_dispatched" not in objective["warnings"]
    kept = [row for row in _result_rows(ctx) if (row.get("verdict") or {}).get("aggregate") == "NOT_DISPATCHED"]
    assert len(kept) == (entered == "while_sending"), kept
    if entered == "while_sending":  # the next delivery reads the reserve anew; the kept refusal buys nothing
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, lambda text: pytest.fail(text)) is False
        assert sends == [] and not trace.get("review_runs") and trace["review_decision"]["trigger"] == "deadline_reserve"


def _closed_before_its_paid_stamp(drive_root, *, task_id="author-task", surface="change", subject=None):
    """A wave whose owner died before its write-ahead paid stamp, closed by the real custody pass
    (``reconcile_review_custody_after_confirmed_process_deaths``): NOT_DISPATCHED, ``nothing_dispatched``, every seat
    ``not_dispatched``, no refusal. ``task_id``, ``surface``, ``subject``: the wave's own, as its record keeps them."""
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.review_state import CommitAttemptRecord, update_state
    from tests.test_review_ledger import BOTH, _facts, _raw

    seats = ("a", "b")
    raws = [_raw(seat, seat, "pending", parts=BOTH, operation_id=f"op-{seat}", operation_state="pending_dispatch",
                 late_result_pending=True) for seat in seats]
    facts = _facts(raws, task_id=task_id, **({"subject": subject} if subject else {}))
    record = review_ledger.build_wave_record(facts, surface=surface, drive_root=drive_root)
    record.revision = 0
    review_ledger.write_record(drive_root, record)
    (drive_root / "locks").mkdir(exist_ok=True)
    update_state(drive_root, lambda state: state.record_attempt(CommitAttemptRecord(
        ts="2026-12-01T00:00:00+00:00", commit_message="wave", status="reviewing", phase="review", task_id=task_id,
        repo_key="/repo", tool_name="review_change", attempt=1, paid=False, late_result_pending=True,
        review_record_id=record.record_id, review_retry_key="review:/repo:index:diff:change",
        review_owner_pid=424242, review_owner_session_id="ended",
        triad_raw_results=[{"slot_id": seat, "model_id": seat, "status": "in_flight", "operation_id": f"op-{seat}",
                            "operation_state": "in_flight", "late_result_pending": True,
                            "review_plan": {"parts": list(BOTH)}} for seat in seats])))
    reconcile_review_custody_after_confirmed_process_deaths(drive_root, {424242})
    closed = review_ledger.load_record(drive_root, record.record_id)
    assert closed["verdict"]["aggregate"] == "NOT_DISPATCHED" and closed["verdict"]["reason"] == "nothing_dispatched"
    assert closed.get("dispatch_refusal") is None and {seat["status"] for seat in closed["rows"]} == {"not_dispatched"}
    return closed


@pytest.mark.parametrize("presence", [False, True], ids=["root", "presence"])
@pytest.mark.parametrize("earlier", ["unsent", "deadline_reserve", "cycles_exhausted", "unknown_send", "answered",
                                     "prior_sent", "earlier_version", "same_answer"])
def test_required_runs_again_only_over_a_wave_proven_unsent(tmp_path, monkeypatch, presence, earlier):
    """R1, #3418: a NOT_DISPATCHED record of this very subject is not one thing. A wave closed before its paid stamp
    (its author died; nothing was sent) and one an earlier deadline reserve refused spend nothing, so a new Required
    finish of an ordinary root or an inline Presence turn seats its floor under the setting in force; so does such a
    wave of an earlier version, read from the task's own ledger. The review-cycle ceiling's refusal stands while that
    ceiling does; a wave a seat answered, one whose operation a Continue superseded was sent and one whose send is
    unknown stand as recorded and are never said unsent: none buys a second wave. Of this very answer under the words
    asked before, such a wave is asked about once (owner, 18.10), never called a revised answer."""
    from ouroboros.review_cycles import review_max_cycles
    from ouroboros.tools import review_result
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path / "work", monkeypatch)
    if presence:
        _presence(ctx)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    subject = {"root_kind": "task_result", "kind": "result", "tree_sha": "e" * 64, "diff_sha": "f" * 64}
    if earlier == "same_answer":  # this very answer under the words asked before (its exact text retained)
        asked = review_result.result_subject(ctx, SimpleNamespace(answer=""), governance_root=ctx.repo_dir,
                                             answer="FINAL ANSWER: 2")
        subject = {**subject, "tree_sha": asked.tree_sha, "diff_sha": asked.diff_sha}
    ledgered = earlier in {"earlier_version", "same_answer"}  # in the task's own ledger, read by the real lookups
    closed = _closed_before_its_paid_stamp(tmp_path / "custody", **(
        {"task_id": ctx.task_id, "surface": "result", "subject": subject} if ledgered else {}))
    seat = closed["rows"][0]
    if earlier == "deadline_reserve":
        closed = {**closed, "dispatch_refusal": {"kind": "deadline_reserve", "message": "skipped",
                                                 "remaining_sec": 3.0, "reserve_sec": 60.0}}
    elif earlier == "cycles_exhausted":
        closed = {**closed, "dispatch_refusal": {"kind": "review_cycles_exhausted", "message": "spent",
                                                 "cap": review_max_cycles()}}
    elif earlier == "unknown_send":
        seat = {**seat, "status": "error", "operation_state": "lost"}
    elif earlier in {"answered", "same_answer"}:  # a seat answered beside counted seats never sent
        seat = {**seat, "status": "responded", "operation_state": "settled"}
    elif earlier == "prior_sent":
        seat = {**seat, "prior_operations": [{"operation_id": "op-a-0", "status": "error",
                                              "physical_dispatch_observed": True}]}
    closed = {**closed, "rows": [seat, *closed["rows"][1:]]}
    if ledgered:
        review_ledger.write_record(review_ledger.ledger_root(ctx), review_ledger.ReviewLedgerRecord.from_dict(closed))
        ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []),
                                 {"source": "owner_mailbox", "content": "Also name the unit.", "msg_id": "m-2"}]
    else:
        real = review_result.settled_result_record

        def recorded(rctx, subject_sha, rows=None, *, refusal=False):
            found = real(rctx, subject_sha, rows, refusal=refusal)
            injected = {**closed, "task_id": rctx.task_id, "subject": {"diff_sha": subject_sha}}
            return found or (injected if refusal else None)

        monkeypatch.setattr(review_result, "settled_result_record", recorded)
    trace, shown = {"tool_calls": []}, []
    result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append)
    if earlier == "same_answer" and not presence:  # asked once; delivered again, that record is bound as it stands
        assert "This exact result had a review that formed no verdict" in shown[0], shown
        assert "earlier version" not in shown[0] and "was not sent" not in shown[0], shown[0]
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False and len(shown) == 1
    runs = [run for run in trace.get("review_runs") or [] if not run.get("superseded_by_revision")]
    if earlier in {"unsent", "deadline_reserve", "earlier_version"}:
        assert len(sends) == 3, "a wave that sent nothing spent nothing: the floor is seated again"
        assert runs and all(run["record_id"] != closed["record_id"] for run in runs), runs
    else:
        assert sends == [], "a standing refusal, an answer, a send or an unknown send buys no second wave"
        assert [run["record_id"] for run in runs] == [closed["record_id"]] and runs[0]["aggregate"] == "NOT_DISPATCHED"
        assert runs[0].get("unsent") is (True if earlier == "cycles_exhausted" else None), runs[0]
    said = {"cycles_exhausted": "was not sent (record", "unknown_send": "whether it reached a reviewer is unknown",
            "answered": "though a reviewer answered", "prior_sent": "though it was sent to a reviewer"}
    if presence:
        assert shown == [], "Presence speech is never held"
    elif earlier in said:
        assert said[earlier] in shown[0] and "reviewed (record" not in shown[0], shown[0]


@pytest.mark.parametrize("revised", [False, True], ids=["this_result", "earlier_version"])
@pytest.mark.parametrize("aggregate", ["PASS", "FAIL", "NOT_DISPATCHED", "QUORUM_FAILED", "DEGRADED"])
def test_a_handback_says_a_verdict_only_for_a_pass_or_fail(aggregate, revised):
    """R1, #3418: the author's handback (``_findings_text``) names a verdict only for a PASS or FAIL. A wave proven
    never sent (NOT_DISPATCHED under its own refusal) says it was not sent, never that it was reviewed; the same
    aggregate without that proof says no verdict formed, never that nothing was sent; a review that formed no verdict
    (QUORUM_FAILED, DEGRADED) says so; an earlier version's own verdict stays that version's."""
    from ouroboros.tools.review_result import _findings_text

    refusal = {"kind": "deadline_reserve", "message": "skipped"} if aggregate == "NOT_DISPATCHED" else None
    record = {"record_id": "r1", "task_id": "t1", "rows": [], "state": "settled", "dispatch_refusal": refusal,
              "verdict": {"aggregate": aggregate, "reason": "quorum_not_met"}}
    text = _findings_text(SimpleNamespace(task_id="t1"), record, revised=revised)
    head, judged = text.splitlines()[0], aggregate in {"PASS", "FAIL"}
    assert ("earlier version" in head) is revised, head
    if judged:
        assert f"(record r1): {aggregate}." in head and "no verdict" not in head and "not sent" not in head, head
    elif aggregate == "NOT_DISPATCHED":
        assert "was not sent (record r1): NOT_DISPATCHED." in head and "reviewed (record" not in head, head
        unproven = _findings_text(SimpleNamespace(task_id="t1"), {**record, "dispatch_refusal": None}, revised=revised)
        assert "No verdict formed on the review of" in unproven and "not sent" not in unproven, unproven
    else:
        assert f"(record r1), but no verdict formed: {aggregate}." in head and "verdict stays" not in head, head
    assert ("this verdict stays that version's" in head) is (revised and judged), head
    if not (aggregate == "PASS" and not revised):
        assert f"acceptance beside this {'verdict' if judged else 'outcome'}." in text, text


# --------------------------------------------- R3, #3418: a known review unread now, and a late adviser over a refusal

def _unreadable(ctx, record_id, how):
    """The record file of ``record_id`` corrupt, or gone; the index still names it."""
    path = review_ledger.record_path(review_ledger.ledger_root(ctx), record_id)
    if how == "corrupt":
        path.write_text("{not a record", encoding="utf-8")
    else:
        path.unlink()


def _card_cause(trace):
    """The task card's cause sentence key for the author's finish this trace derives (``finish_cause``)."""
    from ouroboros.outcomes import _review_axis
    from ouroboros.project_completion_facts import finish_cause

    review = _review_axis(trace)
    return review, finish_cause(review.get("author_finish", ""), review.get("author_finish_over"))


@pytest.mark.parametrize("unread", ["corrupt", "missing"])
def test_a_received_fail_whose_record_is_unread_now_stays_the_fail_the_author_finished_over(tmp_path, monkeypatch, unread):
    """Root, Required, this exact answer, #3418 R4: the FAIL reached its author, then its record became unreadable (corrupt,
    or its file gone) while the index still names it, beside a refusal an older step kept under the same record id. The
    next delivery is the author's decision over that received FAIL, as it is over a readable one: nothing is bought,
    nothing more is shown, no pending finish is invented, the run keeps its verdict and outcome identities, and the card
    says it finished over the FAIL of this answer, never before a verdict."""
    from ouroboros.tools import review_result as rr

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch, answers={"t1": CRITICAL})
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True  # the FAIL, shown
    [run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    received = (run["aggregate_signal"], list(run["outcomes"]))
    assert received[0] == "FAIL" and received[1], run
    ctx._result_review_refused = {run["binding_hash"]: {"ceiling": rr._ceiling(), "record_id": run["record_id"]}}
    states = sorted(rr._outcome_keys(review_ledger.load_record(review_ledger.ledger_root(ctx), run["record_id"])))
    assert states and states != [run["record_id"]], "the FAIL's seat outcomes, as the author received them"
    _unreadable(ctx, run["record_id"], unread)
    # This step also showed a second, different wave (a seat's token and a $0 refusal's bare record id); its states
    # never become this record's: the acceptance reads only this record's own receipts (kept under its own id).
    from ouroboros.review_waiting import _outcome_token
    other = [f"{_outcome_token('review:other-wave:op-2:seat-b:out-2')}#PASS", "other-record"]
    ctx._result_review_shown = [*ctx._result_review_shown, *other]
    assert rr._own_receipts(trace, run["record_id"]) == set(states), trace.get(rr.RECEIVED)
    paid = len(sends)
    ctx._completion_selected = {"action": "finish", "answer": "FINAL ANSWER: 2",
                                "rationale": "Deliver over the FAIL; the finding does not apply."}
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False
    assert len(sends) == paid and len(shown) == 1, "a known review unread now buys and shows nothing more"
    [after] = [item for item in trace["review_runs"] if not item.get("superseded_by_revision")]
    assert after is run and (run["aggregate_signal"], run["outcomes"]) == received and "pending_finish" not in run
    assert run["informed_finish"]["subject_sha"] == run["binding_hash"] and run["informed_finish"].get("pending") is None
    # The acceptance names the outcome states that reached the author, never the bare record id, and says the record
    # itself was not read at this finish.
    assert run["informed_finish"]["record_ids"] == [run["record_id"]], run["informed_finish"]
    assert (run["informed_finish"]["outcomes"], run["informed_finish"]["outcome_detail"]) == (states, "unread"), run["informed_finish"]
    assert not set(other) & set(run["informed_finish"]["outcomes"]), "another wave's shown states are not this record's"
    review, cause = _card_cause(trace)
    assert (review["status"], review["author_finish"]) == ("fail", "author_finish") and "pending_review" not in review
    assert review["author_finish_over"] == {"kind": "same_answer", "verdict": "FAIL"} and cause == "author_finish_over_fail"


@pytest.mark.parametrize("presence", [False, True], ids=["root", "presence"])
@pytest.mark.parametrize("unread", ["corrupt", "missing"])
def test_a_settled_review_never_received_and_unread_now_says_its_verdict_once_and_promises_nothing(
        tmp_path, monkeypatch, unread, presence):
    """Required, this exact answer, #3418 R4: the author's own wave settled FAIL, but the delivery never handed it back and
    its record cannot be read now (corrupt, or gone); the task holds no run of it. A root is told once, by the index's
    verdict, that its record is unread now and no later verdict is awaited (an optional adviser's late answer is not
    ruled out, only not promised); no wave is bought and no pending finish
    promises a late verdict nobody would publish. Its reasoned finish then binds that indexed FAIL with its acceptance.
    Presence speech is never held: the same run binds at once, and no late mark is owed for a record nobody can read."""
    from ouroboros.tools import review_result as rr

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch, answers={"t1": CRITICAL})
    first = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 2", goal="Check the arithmetic")
    assert first["state"] == "settled" and first["aggregate"] == "FAIL", first
    _unreadable(ctx, first["record_id"], unread)
    if presence:
        _presence(ctx)
    owed = []
    monkeypatch.setattr("ouroboros.review_pause.owe_unwaited_review", lambda *a, **kw: owed.append(kw) or True)
    paid = len(sends)
    answer = "FINAL ANSWER: 2"
    if not presence:
        assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True
        assert len(shown) == 1 and first["record_id"] in shown[0] and ": FAIL." in shown[0], shown
        assert "cannot be read now" in shown[0] and "awaits no later verdict" in shown[0], shown[0]
        assert "nothing later will arrive" not in shown[0], "unread now, never a promise that nothing late can arrive"
        assert "pending_review" not in shown[0] and "remains owed" not in shown[0], shown[0]
        assert not trace.get("review_runs"), "nothing is bound before its author answers"
        ctx._completion_selected = {"action": "finish", "answer": answer, "rationale": "The arithmetic is checked."}
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False
    assert len(sends) == paid and len(shown) == (0 if presence else 1) and owed == []
    [run] = [item for item in trace["review_runs"] if not item.get("superseded_by_revision")]
    assert (run["record_id"], run["aggregate_signal"], run["aggregate"]) == (first["record_id"], "FAIL", "FAIL")
    assert "pending_finish" not in run and ("informed_finish" in run) is not presence, run
    review, cause = _card_cause(trace)
    assert review["status"] == "fail" and "pending_review" not in review, review
    if not presence:
        assert review["author_finish_over"] == {"kind": "same_answer", "verdict": "FAIL"} and cause == "author_finish_over_fail"
        # Only the index's verdict reached it: the acceptance names no seat outcome it never read.
        finish = run["informed_finish"]
        assert (finish["outcomes"], finish["outcome_detail"], finish["record_ids"]) == ([], "unread", [first["record_id"]]), finish


@pytest.mark.parametrize("presence", [False, True], ids=["root", "presence"])
def test_a_review_of_this_answer_under_earlier_words_whose_text_is_lost_asks_with_every_row_and_buys_nothing(
        tmp_path, monkeypatch, presence):
    """Required, #3418 R4: this exact answer was reviewed (PASS, received) before my human's words changed, and the
    retained text of that earlier subject cannot be read now while its record can. That review is still found by its
    indexed id: a root is asked once with every current row of my human named (none can be told apart from the lost
    text; none is invented), and delivering again lets it stand for the current request; Presence speech binds it at
    once. Required never buys a review of the same answer over it."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools import review_result as rr

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch)
    ctx._owner_directives = [{"source": "owner_mailbox", "content": "Use miles", "msg_id": "m-3"}]
    answer = "FINAL ANSWER: 2"
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True  # its PASS, handed back once
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False
    [run] = [item for item in trace["review_runs"] if not item.get("superseded_by_revision")]
    reviewed, paid, held = run["binding_hash"], len(sends), len(shown)
    (task_artifact_dir_path(ctx.drive_root, ctx.task_id) / "source_handles" / "tool_results"
     / f"result-subject-{reviewed[:16]}-{reviewed}.txt").unlink()
    assert rr._retained_subject_text(ctx, reviewed) == ""
    words = "Requirement change: give the distance in kilometres."
    ctx._owner_directives = [*ctx._owner_directives, {"source": "owner_mailbox", "content": words, "msg_id": "m-2"}]
    if presence:
        _presence(ctx)
    else:
        assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True, "asked once"
        asked = shown[-1]
        assert "before what was asked last changed" in asked and run["record_id"] in asked, asked
        assert words in asked and "msg m-2]" in asked and "msg m-3]" in asked, "every current row, whole"
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False
    assert len(sends) == paid, "Required buys no review of the same answer over its known review"
    assert len(shown) == held + (0 if presence else 1)
    [run] = [item for item in trace["review_runs"] if not item.get("superseded_by_revision")]
    assert (run["aggregate_signal"], run.get("earlier_request")) == ("PASS", True) and run["binding_hash"] != reviewed


def test_a_running_review_of_this_answer_under_earlier_words_whose_text_is_lost_stays_the_one_owed(tmp_path, monkeypatch):
    """Required, root, #3418 R5 (3): a paid review of this exact answer is still running under earlier owner words, and
    the retained text of its subject cannot be read now. It is still the review this delivery owes: its record id is
    read at $0 and the author gets the failed rejoin's explicit choice (its recorded outcomes, finish now or collect
    again), never a second default wave of the same answer. An explicit finish then binds that same running review."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    answer_seat, _starts = _pending_then_answering_seat("t2", "lost-subject-text")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer_seat))
    answer = "FINAL ANSWER: 2"
    first = run_review_change(ctx, subject="result", answer=answer)
    assert first["state"] == "pending" and len(sends) == 3
    root, record_id = review_ledger.ledger_root(ctx), first["record_id"]
    reviewed = review_ledger.load_record(root, record_id)["subject"]["diff_sha"]
    ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []),
                             {"source": "owner_mailbox", "content": "Also give the unit.", "msg_id": "m-2"}]
    (task_artifact_dir_path(ctx.drive_root, ctx.task_id) / "source_handles" / "tool_results"
     / f"result-subject-{reviewed[:16]}-{reviewed}.txt").unlink()
    assert rr._retained_subject_text(ctx, reviewed) == ""
    trace, shown = {"tool_calls": []}, []
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True
    [notice] = shown
    assert len(sends) == 3, "no second wave of the same answer is bought over the running one"
    assert record_id in notice and "Could not rejoin collection" in notice and "pending_review=finish" in notice, notice
    assert "Also give the unit." not in notice, "newer owner words are never shown as the original request"
    assert ctx._result_review_pending == record_id and not trace.get("review_runs")
    ctx._acceptance_pending_review_choice = "finish"
    ctx._completion_selected = {"action": "finish", "answer": answer, "pending_review": "finish",
                                "rationale": "Deliver now; that review settles later."}
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False
    assert len(sends) == 3 and len(shown) == 1
    [run] = trace["review_runs"]
    assert (run["record_id"], run["pending_finish"]) == (record_id, True), run
    assert review_ledger.load_record(root, record_id)["state"] == "pending"


def test_an_earlier_versions_review_unread_now_keeps_required_from_buying_a_floor_for_the_revision(tmp_path, monkeypatch):
    """Required, root, #3418 R4: the FAIL of version A reached its author, A's record then became unreadable, and the
    author delivers a revised B. The unreadable review is still the one chosen for this result (as a readable one is,
    ``_revised``): no floor is bought for B; the author is told once that A's review cannot be read and B was not
    reviewed, then B delivers beside A's verdict as that version's, never as a review of B's bytes."""
    from ouroboros.tools import review_result as rr

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch, answers={"t1": CRITICAL})
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True  # A's FAIL, shown
    [run] = [item for item in trace["review_runs"] if not item.get("superseded_by_revision")]
    reviewed, paid = run["binding_hash"], len(sends)
    _unreadable(ctx, run["record_id"], "corrupt")
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is True
    told = shown[-1]
    assert len(sends) == paid and len(shown) == 2, "no floor is bought over the known review of A"
    assert told.startswith("[Result review] An earlier version of your result has a settled review") and ": FAIL." in told
    assert "cannot be read now" in told and "was not reviewed" in told and "pending_review" not in told, told
    ctx._completion_selected = {"action": "finish", "answer": "FINAL ANSWER: 3", "rationale": "B fixes the finding."}
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 3", trace, shown.append) is False
    assert len(sends) == paid and len(shown) == 2
    [after] = [item for item in trace["review_runs"] if not item.get("superseded_by_revision")]
    assert after is run and run["earlier_revision"] is True and run["reviewed_subject_sha"] == reviewed != run["binding_hash"]
    review, cause = _card_cause(trace)
    assert review["author_finish_over"] == {"kind": "earlier_version", "verdict": "FAIL"} and cause == "author_finish_revised"


@pytest.mark.parametrize("root", [True, False], ids=["root", "child"])
def test_a_lost_rejoin_offers_only_the_finish_this_task_can_use(tmp_path, monkeypatch, root):
    """#3418 R4: a running review this task cannot rejoin (its record unread now) is a collection gap. A root is offered
    ``pending_review=finish`` (accepted on a root only) and a bare reasoned finish still waits; a child is never offered
    that choice, so its reasoned finish of this answer is how it delivers beside the gap. Either way the finish binds
    that same review pending, with no request sent and no verdict invented."""
    import pathlib

    import ouroboros.tools.review_change as review_change_mod
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.tools import review_result as rr

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto", root=root)
    answer = "The summary is in summary.md."
    subject = rr.result_subject(ctx, SimpleNamespace(answer=""), governance_root=pathlib.Path(serving_repo_dir_for(ctx)),
                                answer=answer)
    monkeypatch.setattr(rr, "_result_rows", lambda ctx: [
        {"record_id": "rl-running", "state": "pending", "subject": {"diff_sha": subject.diff_sha}}])
    monkeypatch.setattr(review_change_mod, "run_review_change",
                        lambda *_a, **kw: pytest.fail(f"nothing is sent or rejoined without its round: {kw}"))
    trace, shown = {"tool_calls": []}, []
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True
    assert "Could not rejoin collection of the original review (record rl-running)" in shown[0], shown
    assert ("pending_review=finish" in shown[0]) is root and rr.pending_review_choice_offered(ctx) is root
    ctx._completion_selected = {"action": "finish", "answer": answer, "rationale": "Deliver beside the lost collection."}
    if root:
        assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True, "a root chooses pending_review"
        ctx._completion_selected = {**ctx._completion_selected, "pending_review": "finish"}
        ctx._acceptance_pending_review_choice = "finish"
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False
    [run] = trace["review_runs"]
    assert (run["record_id"], run["pending_finish"], run["aggregate_signal"]) == ("rl-running", True, "")
    review, cause = _card_cause(trace)
    assert (review["status"], review["author_finish"]) == ("awaiting", "author_finish_pending")
    assert review["author_finish_over"] == {"kind": "before_verdict", "verdict": ""} and cause == "author_finish_pending"


def test_a_finish_before_a_continued_seat_keeps_the_verdict_its_run_received():
    """#3418 R4: a FAIL of this answer reached its author, a seat was continued (the record runs again), and the author
    finished before it answered. The finish keeps the received FAIL (never "before a verdict") and names the outcomes the
    record holds now, never the bare record id over them; the review stays pending for its late answer."""
    from ouroboros.outcomes import _review_axis
    from ouroboros.tools import review_result as rr

    ctx = SimpleNamespace(_completion_selected={"rationale": "The finding is disclosed."}, task_metadata={}, task_id="t")
    trace: dict = {}
    closed = {"seat_id": "s1", "operation_id": "op-1", "status": "complete",
              "outcome": {"outcome_id": "out-1", "status": "complete"}}
    record = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": "current"}, "rows": [closed],
              "verdict": {"aggregate": "FAIL", "reason": "", "critical_findings": [{"item": "x"}]}}
    rr._bind_review_run(trace, record, "current", "advisory")
    continued = {**record, "state": "pending", "rows": [closed, {"seat_id": "s2", "operation_id": "op-2",
                                                                  "status": "pending", "operation_state": "in_flight"}]}
    assert rr._finish_pending(ctx, trace, "rec-1", SimpleNamespace(diff_sha="current"), continued) is False
    [run] = trace["review_runs"]
    assert run["pending_finish"] is True and run["informed_finish"]["outcomes"] == sorted(rr._outcome_keys(continued))
    axis = _review_axis(trace)
    assert (axis["status"], axis["author_finish"]) == ("fail", "author_finish")
    assert axis["author_finish_over"] == {"kind": "same_answer", "verdict": "FAIL"}, axis


@pytest.mark.parametrize("fault", ["torn", "absent"])
def test_an_authors_exact_review_unread_for_one_read_keeps_its_id_and_buys_nothing(tmp_path, monkeypatch, fault):
    """The author's own wave of this exact answer (its own question: a round the host's floor would not rejoin) settles
    FAIL; the delivery's one read of that record fails once (torn, or briefly absent) and the source then recovers. The
    known record id is read again by that id (``review_result._read``), never looked up afresh and lost: no wave is
    bought (a second discovery that read it back and reported absence seated Required's floor under the default round),
    and the FAIL reaches its author under its own id, then binds as its acceptance."""
    from ouroboros.tools import review_result as rr

    ctx, sends, trace, shown = _floor_review(tmp_path, monkeypatch, answers={"t1": CRITICAL})
    first = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 2", goal="Check the arithmetic",
                              author_questions=["Is 2 the answer?"])
    assert first["state"] == "settled" and first["aggregate"] == "FAIL", first
    paid, real, faults = len(sends), review_ledger.load_record, []

    def once(drive, record_id):
        if record_id == first["record_id"] and not faults:
            faults.append(record_id)
            if fault == "torn":
                raise ValueError("record torn mid-write")
            return None
        return real(drive, record_id)

    monkeypatch.setattr(review_ledger, "load_record", once)
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
    assert faults == [first["record_id"]] and len(sends) == paid, "a known review unread once buys no wave"
    assert first["record_id"] in shown[0] and "FAIL" in shown[0], shown
    assert rr.result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False, "the mind decided"
    [run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    record = real(review_ledger.ledger_root(ctx), first["record_id"])
    assert run["record_id"] == first["record_id"] and run["informed_finish"]["outcomes"] == sorted(rr._outcome_keys(record))
    assert len(sends) == paid and len(shown) == 1


@pytest.mark.parametrize("unread", ["missing", "corrupt", "no_round"])
def test_a_running_review_unread_with_its_round_is_never_rejoined_under_another(tmp_path, monkeypatch, unread):
    """Collecting the running review needs its record's own round: one unread now (gone, corrupt) or naming none is a
    collection gap, never a crash and never a rejoin under a key derived again from the content."""
    import pathlib

    import ouroboros.tools.review_change as review_change_mod
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.tools import review_result as rr

    ctx = _floor_ctx(tmp_path, monkeypatch, mode="auto")
    answer = "The summary is in summary.md."
    subject = rr.result_subject(ctx, SimpleNamespace(answer=""), governance_root=pathlib.Path(serving_repo_dir_for(ctx)),
                                answer=answer)
    rows = [{"record_id": "rl-running", "state": "pending", "subject": {"diff_sha": subject.diff_sha}}]
    monkeypatch.setattr(rr, "_result_rows", lambda ctx: rows)
    if unread == "corrupt":
        path = review_ledger.record_path(review_ledger.ledger_root(ctx), "rl-running")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not a record", encoding="utf-8")
    elif unread == "no_round":
        real = review_ledger.load_record
        stub = {"record_id": "rl-running", "state": "pending", "rows": [], "brief": {}, "fingerprints": {}}
        monkeypatch.setattr(review_ledger, "load_record",
                            lambda drive, rid: dict(stub) if rid == "rl-running" else real(drive, rid))
    monkeypatch.setattr(review_change_mod, "run_review_change",
                        lambda *_a, **kw: pytest.fail(f"nothing is sent or rejoined without its round: {kw}"))
    shown = []
    assert rr.result_review_at_delivery(ctx, answer, {"tool_calls": []}, shown.append) is True
    assert "Could not rejoin collection of the original review (record rl-running)" in shown[0], shown


def _mixed_refusal(tmp_path, ctx, answer):
    """A settled NOT_DISPATCHED wave of exactly ``answer`` whose counted seats were never sent while two added advisers
    still answer: not proven unsent (``_unsent``), so it stands. Its record id."""
    import pathlib

    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.tools import review_result as rr

    asked = rr.result_subject(ctx, SimpleNamespace(answer=""), governance_root=pathlib.Path(serving_repo_dir_for(ctx)),
                              answer=answer)  # as the delivery step freezes it
    subject = {"root_kind": "task_result", "kind": "result", "tree_sha": asked.tree_sha, "diff_sha": asked.diff_sha}
    closed = _closed_before_its_paid_stamp(tmp_path / "custody", task_id=ctx.task_id, surface="result", subject=subject)
    advisers = [{**closed["rows"][0], "seat_id": seat, "operation_id": f"op-{seat}", "status": "pending",
                 "operation_state": "in_flight", "additional": True, "outcome": {}} for seat in ("adv-c", "adv-d")]
    record = {**closed, "rows": [*closed["rows"], *advisers]}
    review_ledger.write_record(review_ledger.ledger_root(ctx), review_ledger.ReviewLedgerRecord.from_dict(record))
    return record["record_id"]


def _adviser_answers(root, record_id, seat, remark):
    """One added adviser of the mixed wave answers late (``review_ledger.settle_pending_payload``'s merge for a settled
    mixed record): its row closes with its own outcome and its finding joins ``additional_findings``."""
    def mutate(record):
        rows = [{**row, "status": "responded", "operation_state": "settled",
                 "outcome": {"status": "responded", "outcome_id": f"op-{seat}:{seat}"}}
                if row["seat_id"] == seat else row for row in record["rows"]]
        verdict = dict(record["verdict"])
        verdict["additional_findings"] = [*(verdict.get("additional_findings") or []), {
            "item": "late_detail", "verdict": "FAIL", "severity": "advisory", "reason": remark, "seat_id": seat}]
        return {**record, "rows": rows, "verdict": verdict}

    return review_ledger.revise_record(root, record_id, mutate)


@pytest.mark.parametrize("cold", [False, True], ids=["same_process", "cold_continuation"])
def test_a_late_advisers_new_finding_reaches_the_author_once_over_a_shown_refusal(tmp_path, monkeypatch, cold):
    """A mixed NOT_DISPATCHED wave is shown and kept as no refusal (only a wave proven unsent is). A refusal cache an
    older step kept for it anyway (seeded here, carried by the real checkpoint writer across a cold continuation) never
    answers for that readable record: each adviser's late finding is handed back once, never one already received
    again, the same record ID gaining a result included; the next delivery is the author's acceptance of the outcome IDs
    it received, on that record's own run, and new owner words are still asked about. Nothing is sent."""
    from ouroboros.tools import review_result as rr
    from tests.test_working_checkpoint import cold_continuation

    ctx, sends, trace, shown = _floor_review(tmp_path / "work", monkeypatch)
    answer = "FINAL ANSWER: 2"
    root, record_id = review_ledger.ledger_root(ctx), _mixed_refusal(tmp_path, ctx, answer)
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True
    assert record_id in shown[0] and not getattr(ctx, "_result_review_refused", None), "a mixed wave is kept as none"
    [first_run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    legacy = {first_run["binding_hash"]: {"ceiling": rr._ceiling(), "record_id": record_id}}  # an older step's keeping
    ctx._result_review_refused = dict(legacy)
    _adviser_answers(root, record_id, "adv-c", "ADVISER-C-REMARK")
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True, "the kept refusal is not the answer"
    assert "ADVISER-C-REMARK" in shown[1], shown[1]
    if cold:
        ctx, trace = cold_continuation(ctx, trace, monkeypatch)
        assert ctx._result_review_refused == legacy and ctx._result_review_shown, "restored with what was shown"
    _adviser_answers(root, record_id, "adv-d", "ADVISER-D-REMARK")
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True
    assert "ADVISER-D-REMARK" in shown[2] and "ADVISER-C-REMARK" not in shown[2], shown[2]
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is False and len(shown) == 3
    record = review_ledger.load_record(root, record_id)
    [run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    assert run["record_id"] == record_id and run["informed_finish"]["outcomes"] == sorted(rr._outcome_keys(record))
    assert run["informed_finish"]["record_ids"] == [record_id]
    words = "Also name the second apple."
    ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []),
                             {"source": "owner_mailbox", "content": words, "msg_id": "m-legacy"}]
    assert rr.result_review_at_delivery(ctx, answer, trace, shown.append) is True and words in shown[-1], shown[-1]
    assert sends == []


# --------------------------------------------- R5: a finish names only the received outcome, version and author of its review

def _seat(seat, outcome=None):
    """A closed seat with its outcome, or (``outcome`` None) one still answering."""
    if outcome is None:
        return {"seat_id": seat, "operation_id": f"op-{seat}", "status": "pending", "operation_state": "in_flight"}
    return {"seat_id": seat, "operation_id": f"op-{seat}", "status": "complete",
            "outcome": {"outcome_id": outcome, "status": "complete"}}


def _reasoned(rationale="Deliver now; the review settles later.", **chosen):
    return SimpleNamespace(_completion_selected={"rationale": rationale, **chosen}, task_metadata={}, task_id="t")


def test_a_finish_before_the_verdict_names_only_the_snapshot_it_read(monkeypatch):
    """R5 (1): the record is read once for a pending finish. What that read showed (nothing new here) is all the
    acceptance names: an answer landing between a second read and the binding is never named as received."""
    from ouroboros.tools import review_result as rr

    first = {"record_id": "rec-1", "state": "pending", "subject": {"diff_sha": "current"}, "verdict": {},
             "rows": [_seat("s1", "out-1"), _seat("s2")]}
    later = {**first, "rows": [_seat("s1", "out-1"), _seat("s2", "out-2")]}
    reads: list = []
    monkeypatch.setattr(rr, "_read", lambda _ctx, record_id: reads.append(record_id) or (first if len(reads) == 1 else later))
    ctx, trace, shown = _reasoned(), {}, []
    ctx._result_review_shown = sorted(rr._outcome_keys(first))  # s1 already reached the author
    assert rr._finish_or_ready(ctx, trace, "rec-1", shown.append, SimpleNamespace(diff_sha="current"), {}) is False
    [run] = trace["review_runs"]
    assert reads == ["rec-1"] and shown == [] and run["pending_finish"] is True
    assert run["informed_finish"]["outcomes"] == sorted(rr._outcome_keys(first)) != sorted(rr._outcome_keys(later))


@pytest.mark.parametrize("snapshot", [True, False], ids=["read", "unread"])
def test_a_pending_finish_of_a_revision_keeps_the_version_its_reviewers_judged(snapshot):
    """R5 (2): the FAIL of version A reached its author, a seat of that review was continued, and the author finished a
    revised B before it answered. The run stays A's review beside B (``earlier_version``), read from the record or,
    unread, from its indexed subject; the card never says the reviewers failed B and B was delivered unchanged."""
    from ouroboros.project_completion_facts import finish_cause
    from ouroboros.tools import review_result as rr

    ctx, trace = _reasoned("B fixes the finding."), {}
    record = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": "a-sha", "tree_sha": "a-tree"},
              "rows": [_seat("s1", "out-1")], "verdict": {"aggregate": "FAIL", "critical_findings": [{"item": "x"}]}}
    rr._bind_review_run(trace, record, "a-sha", "advisory")
    continued = {**record, "state": "pending", "rows": [_seat("s1", "out-1"), _seat("s2")]}
    revised = SimpleNamespace(diff_sha="b-sha", tree_sha="b-tree")
    assert rr._finish_pending(ctx, trace, "rec-1", revised, continued if snapshot else None,
                              reviewed={"diff_sha": "a-sha", "tree_sha": "a-tree"}) is False
    [run] = trace["review_runs"]
    assert (run["binding_hash"], run["earlier_revision"], run["reviewed_subject_sha"]) == ("b-sha", True, "a-sha"), run
    review, cause = _card_cause(trace)
    assert review["author_finish_over"] == {"kind": "earlier_version", "verdict": "FAIL"} and cause == "author_finish_revised"
    assert finish_cause(review["author_finish"], review["author_finish_over"]) != "author_finish_over_fail"


@pytest.mark.parametrize("aggregate,status", [("PASS", "pass"), ("FAIL", "fail"), ("", "awaiting")])
def test_a_finish_beside_a_continued_seat_keeps_a_received_pass(aggregate, status):
    """R5 (3): a verdict that reached its author stays the review's status while a continued seat still runs: a PASS
    is a pass (no author finish over it) whose late review is still named for its late verdict, a FAIL stays a FAIL
    and nothing pending can turn it, and only a finish before any verdict awaits one."""
    from ouroboros.outcomes import _review_axis
    from ouroboros.tools import review_result as rr

    ctx, trace = _reasoned(), {}
    record = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": "current"}, "rows": [_seat("s1", "out-1")],
              "verdict": {"aggregate": aggregate, "critical_findings": [{"item": "x"}] if aggregate == "FAIL" else []}}
    if aggregate:
        rr._bind_review_run(trace, record, "current", "advisory")
    continued = {**record, "state": "pending", "rows": [_seat("s1", "out-1"), _seat("s2")]}
    rr._finish_pending(ctx, trace, "rec-1", SimpleNamespace(diff_sha="current"), continued)
    axis = _review_axis(trace)
    assert axis["status"] == status, axis
    assert ("pending_review" in axis) is (status != "fail"), axis
    if status == "pass":
        assert "author_finish" not in axis and axis["pending_review"] == {"record_id": "rec-1", "subject_sha": "current"}


def test_outcomes_a_handback_showed_before_any_binding_stay_this_records_when_it_is_unread(monkeypatch):
    """R5 (4): the question about changed owner words carried a review's findings before any run was bound to it. When
    its record cannot be read at the next finish, the acceptance still names the states that handback showed, from this
    record's own receipt in the task's trace (never the step's shared list, which holds other waves too)."""
    from ouroboros.tools import review_result as rr

    monkeypatch.setattr("ouroboros.review_waiting.acknowledge_delivery", lambda *_a, **_k: None)
    ctx, trace, held = _reasoned("The new words change nothing asked."), {}, []
    record = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": "earlier-words", "tree_sha": "answer"},
              "rows": [_seat("s1", "out-1")], "verdict": {"aggregate": "FAIL"}}
    assert rr._show(ctx, held.append, "[Result review] earlier request", record, "earlier_request", llm_trace=trace)
    assert not trace.get("review_runs"), "shown before any run is bound"
    ctx._result_review_request_asked, ctx._result_review_shown = [["rec-1", "current-words"]], []
    row = {"record_id": "rec-1", "subject": record["subject"], "verdict": {"aggregate": "FAIL"}}
    subject = SimpleNamespace(diff_sha="current-words", tree_sha="answer")
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is False
    [run] = trace["review_runs"]
    finish = run["informed_finish"]
    assert run["earlier_request"] is True and len(held) == 1
    assert (finish["outcomes"], finish["outcome_detail"]) == (sorted(rr._outcome_keys(record)), "unread"), finish


def test_a_running_review_of_an_earlier_version_whose_text_is_lost_is_never_bought_again(tmp_path, monkeypatch):
    """R5 (5): Required, root. A paid review of version A still runs and A's retained subject text cannot be read now;
    the author delivers a revised B. That running review is still the one owed: its record id is read at $0 and the
    failed rejoin's explicit choice is offered, never a second floor for B. A finish then binds it pending, as A's."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools import review_result as rr
    from tests.test_review_change_end_to_end import _pending_then_answering_seat

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    answer_seat, _starts = _pending_then_answering_seat("t2", "lost-version-text")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer_seat))
    first = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 2")
    assert first["state"] == "pending" and len(sends) == 3
    root, record_id = review_ledger.ledger_root(ctx), first["record_id"]
    reviewed = review_ledger.load_record(root, record_id)["subject"]["diff_sha"]
    (task_artifact_dir_path(ctx.drive_root, ctx.task_id) / "source_handles" / "tool_results"
     / f"result-subject-{reviewed[:16]}-{reviewed}.txt").unlink()
    trace, shown, revised = {"tool_calls": []}, [], "FINAL ANSWER: 3"
    assert rr.result_review_at_delivery(ctx, revised, trace, shown.append) is True
    assert len(sends) == 3 and len(shown) == 1, "no floor is bought for B over A's running review"
    assert "Could not rejoin collection" in shown[0] and record_id in shown[0], shown[0]
    ctx._acceptance_pending_review_choice = "finish"
    ctx._completion_selected = {"action": "finish", "answer": revised, "pending_review": "finish",
                                "rationale": "B stands; A's review settles later."}
    assert rr.result_review_at_delivery(ctx, revised, trace, shown.append) is False
    assert len(sends) == 3 and len(shown) == 1
    [run] = [item for item in trace["review_runs"] if not item.get("superseded_by_revision")]
    assert (run["record_id"], run["pending_finish"], run["earlier_revision"]) == (record_id, True, True), run
    assert run["reviewed_subject_sha"] == reviewed != run["binding_hash"]


def test_a_childs_result_reviews_never_crowd_out_or_stand_for_this_tasks_own(tmp_path, monkeypatch):
    """R5 (6): a child's result reviews share this root's index (``root_task_id``), newer and of the same answer digest.
    The delivery reads this task's own records alone, so sixty of the child's, and sixty newer looks of this task's
    advisers alone, neither stand for this answer nor push its own review out of reach."""
    from ouroboros.tools import review_result as rr

    ctx = _floor_ctx(tmp_path, monkeypatch)
    root = review_ledger.ledger_root(ctx)
    review_ledger.ledger_dir(root, create=True)

    def row(record_id, task_id):
        return {"record_id": record_id, "revision": 1, "state": "settled", "task_id": task_id,
                "root_task_id": ctx.task_id, "surface": "result", "panel": {"seats": 3},
                "subject": {"diff_sha": "same-answer", "tree_sha": "same-tree"}, "verdict": {"aggregate": "PASS"}}

    rows = [row("rl-own", ctx.task_id), *(row(f"rl-child-{index}", "child-task") for index in range(60)),
            *({**row(f"rl-heard-{index}", ctx.task_id), "panel": {"seats": 0, "additional_seats": 1}} for index in range(60))]
    review_ledger.index_path(root).write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    assert [item["record_id"] for item in rr._result_rows(ctx)] == ["rl-own"]


def test_an_unread_verdict_a_reasoned_finish_never_received_is_told_once():
    """R5 (Fable): this answer's review settled FAIL, its record cannot be read now and the verdict never reached the
    author, whose first delivery already carries a reasoned finish. A rationale is no receipt: the indexed verdict is
    told once, then the next delivery binds it with the acceptance of what reached the author."""
    from ouroboros.tools import review_result as rr

    ctx = _reasoned("Deliver.", action="finish", answer="FINAL ANSWER: 2")
    row = {"record_id": "rec-1", "subject": {"diff_sha": "current", "tree_sha": "answer"}, "verdict": {"aggregate": "FAIL"}}
    subject, trace, held = SimpleNamespace(diff_sha="current", tree_sha="answer"), {}, []
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is True
    assert len(held) == 1 and ": FAIL." in held[0] and not trace.get("review_runs"), held
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is False
    [run] = trace["review_runs"]
    assert len(held) == 1 and run["aggregate"] == "FAIL" and run["informed_finish"]["outcome_detail"] == "unread"


def test_a_wave_receipt_of_a_pending_answer_never_claims_the_later_fail_was_received():
    """A full tool receipt of this wave's pending answer reached the author; the wave
    then settled FAIL, which was never shown, and its record cannot be read now. The first handback must still name the
    FAIL: a receipt names a wave and the states it rendered, never which verdict it carried."""
    from ouroboros.tools import review_result as rr

    ctx, trace, held = _reasoned("Deliver.", action="finish", answer="FINAL ANSWER: 2"), {}, []
    trace["tool_calls"] = [{"tool": "review_change", "args": {"subject": "result"},
                            "tool_result_meta": {"review_delivery": {"record_id": "rec-1",
                                                                     "outcome_states": ["op-s2#pending"]}}}]
    assert "rec-1" in rr._own_receipts(trace, "rec-1"), "the pending answer's whole receipt did reach the author"
    row = {"record_id": "rec-1", "subject": {"diff_sha": "current", "tree_sha": "answer"},
           "verdict": {"aggregate": "FAIL"}}
    subject = SimpleNamespace(diff_sha="current", tree_sha="answer")
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is True
    assert len(held) == 1 and ": FAIL." in held[0], held


def test_a_verdict_shown_while_settled_stays_known_when_its_record_becomes_unreadable(monkeypatch):
    """What we showed of the record while it was already settled with that verdict is
    our record that the verdict reached its author. The record may become unreadable later; the verdict is then not
    told again, and the next delivery binds it."""
    from ouroboros.tools import review_result as rr

    monkeypatch.setattr("ouroboros.review_waiting.acknowledge_delivery", lambda *_a, **_k: None)
    ctx, trace, held = _reasoned("Deliver.", action="finish", answer="FINAL ANSWER: 2"), {}, []
    record = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": "current", "tree_sha": "answer"},
              "rows": [_seat("s1", "out-1")], "verdict": {"aggregate": "FAIL"}}
    # A handback can catch the just-settled record but list only the newly ready seats.
    assert rr._ready_first(ctx, trace, "rec-1", held.append, record)
    assert "FAIL" not in held[-1] and rr._shown_verdict(trace, "rec-1") == ""
    assert rr._show(ctx, held.append, "[Result review] Your result: FAIL.", record, "findings", llm_trace=trace)
    assert rr._shown_verdict(trace, "rec-1") == "FAIL", trace.get(rr.RECEIVED)
    later = {**record, "state": "pending", "verdict": {}, "rows": [*record["rows"], _seat("s2", "out-2")]}
    assert rr._ready_first(ctx, trace, "rec-1", held.append, later)
    assert "FAIL" not in held[-1] and rr._shown_verdict(trace, "rec-1") == "FAIL"
    row = {"record_id": "rec-1", "subject": record["subject"], "verdict": {"aggregate": "FAIL"}}
    subject = SimpleNamespace(diff_sha="current", tree_sha="answer")
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is False
    assert len(held) == 3, held
    [run] = trace["review_runs"]
    assert run["aggregate"] == "FAIL"


def _never_requested(*_args, **_kwargs):
    raise AssertionError("no new review is requested")


def _delivery_reads(monkeypatch, subject, rows, records):
    """Each delivery reads the index as ``rows[0]`` and the record as ``records[0]``, swapped by the test between
    deliveries; nothing else is read and nothing is sent."""
    from ouroboros.tools import review_result as rr

    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "auto")
    monkeypatch.setattr("ouroboros.body_candidate.serving_repo_dir_for", lambda _ctx: ".")
    monkeypatch.setattr("ouroboros.review_waiting.acknowledge_delivery", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.tools.review_change.run_review_change", _never_requested)
    monkeypatch.setattr(rr, "_is_root", lambda *_a: True)
    monkeypatch.setattr(rr, "result_subject", lambda *_a, **_k: subject)
    monkeypatch.setattr(rr, "_result_rows", lambda _ctx: rows[0])
    monkeypatch.setattr(rr, "_read", lambda _ctx, _record_id: records[0])


@pytest.mark.parametrize("snapshot", ["settled", "running"])
def test_a_pending_finish_over_a_record_settled_since_its_index_was_read_names_its_verdict_first(monkeypatch, snapshot):
    """The index still read this answer's review as running when its author chose pending_review=finish; the one read
    of its record found it settled FAIL. That review runs no longer: it is handed back whole, naming the FAIL, before a
    decision is taken over it, and the next delivery binds that decision. A record that still runs is handed back as
    its seats' answers only, naming no verdict."""
    from ouroboros.tools import review_result as rr

    subject = SimpleNamespace(diff_sha="same", tree_sha="bytes")
    record = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": "same", "tree_sha": "bytes"},
              "rows": [_seat("s1", "out-1"), _seat("s2", "out-2"), _seat("s3", "out-3")],
              "verdict": {"aggregate": "FAIL", "reason": "critical_findings",
                          "critical_findings": [{"item": "missing_section", "reason": "One item was absent."}]}}
    if snapshot == "running":
        record = {**record, "state": "pending", "rows": [*record["rows"][:2], _seat("s3")],
                  "verdict": {"aggregate": "NOT_PERFORMED", "reason": "review_late_result_pending"}}
    indexed = {"record_id": "rec-1", "state": "settled", "subject": record["subject"], "verdict": {"aggregate": "FAIL"}}
    rows, records = [[{**indexed, "state": "pending", "verdict": {"aggregate": "NOT_PERFORMED"}}]], [record]
    _delivery_reads(monkeypatch, subject, rows, records)
    ctx, trace, held = _reasoned("Deliver despite the stopped seat.", action="finish", answer="One answer"), {}, []
    ctx._result_review_pending, ctx._acceptance_pending_review_choice = "rec-1", "finish"

    assert rr.result_review_at_delivery(ctx, "One answer", trace, held.append) is True
    if snapshot == "running":
        assert "FAIL" not in held[0] and "Recorded outcomes not yet shown" in held[0], held
        assert rr._shown_verdict(trace, "rec-1") == ""
        return
    assert ": FAIL." in held[0] and "missing_section" in held[0], held
    assert rr._shown_verdict(trace, "rec-1") == "FAIL" and ctx._acceptance_pending_review_choice == ""
    rows[0] = [indexed]  # the index caught up with the record
    assert rr.result_review_at_delivery(ctx, "One answer", trace, held.append) is False
    [run] = trace["review_runs"]
    review, cause = _card_cause(trace)
    assert len(held) == 1 and run["informed_finish"]["outcomes"] and review["status"] == "fail", review
    assert cause == "author_finish_over_fail"


@pytest.mark.parametrize("receipt", ["whole", "partial"])
def test_a_fail_returned_whole_after_a_shown_pass_is_what_a_pending_finish_goes_over(tmp_path, monkeypatch, receipt):
    """A handback showed this answer's PASS. A seat of that review then answered FAIL and another stopped; the
    author's collection returned the settled FAIL whole through review_change, then the stopped seat was reopened (a
    ledger revision models that continuation) and still answers when the author finishes with pending_review=finish.
    The card names the FAIL that response told, never the PASS shown before it. The same response delivered only in
    part is no receipt: the FAIL's new answer is handed back first and no finish is taken over any verdict."""
    import copy

    from ouroboros.tools import review_result as rr
    from ouroboros.tools.review_change import _handle_review_change
    from ouroboros.tools.review_collection import reference_for

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
    answer, root = "FINAL ANSWER: 2", review_ledger.ledger_root(ctx)
    record_id = run_review_change(ctx, subject="result", answer=answer)["record_id"]
    trace, held = {"tool_calls": []}, []
    assert rr.result_review_at_delivery(ctx, answer, trace, held.append) is True and ": PASS." in held[0], held

    def answered_and_stopped(record):
        rows = copy.deepcopy(record["rows"])
        seats = {row["seat_id"]: row for row in rows}
        seats["t2"]["outcome"] = {**seats["t2"]["outcome"], "outcome_id": "t2-later-answer"}
        seats["s1"].update(status="error")
        seats["s1"]["outcome"] = {**seats["s1"]["outcome"], "outcome_id": "s1-stopped", "status": "error"}
        finding = {**json.loads(CRITICAL)[0], "seat_id": "t2"}
        return {**record, "rows": rows, "verdict": {**record["verdict"], "aggregate": "FAIL",
                                                    "reason": "critical_findings", "critical_findings": [finding]}}

    review_ledger.revise_record(root, record_id, answered_and_stopped)
    reference = reference_for(review_ledger.load_record(root, record_id))
    ctx._active_builtin_tool_result = None
    text = _handle_review_change(ctx, review_reference=reference)
    meta = dict(ctx._active_builtin_tool_result.meta)  # the ordinary tool loop records a plain dict in the trace
    trace["tool_calls"].append({"tool": "review_change", "args": {"review_reference": reference},
                                "tool_result_meta": meta, **({"result_partial": True} if receipt == "partial" else {})})
    returned = json.JSONDecoder().raw_decode(text)[0]
    assert (returned["state"], returned["aggregate"], meta["review_delivery"]["verdict"]) == ("settled", "FAIL", "FAIL")

    def continued(record):
        rows = copy.deepcopy(record["rows"])
        seat = next(row for row in rows if row["seat_id"] == "s1")
        stopped = seat.pop("operation_id")
        seat.pop("outcome", None)
        seat.update(operation_id=f"{stopped}-continued", superseded_operation_ids=[stopped], status="pending",
                    operation_state="in_flight")
        verdict = {**record["verdict"], "aggregate": review_ledger.VERDICT_NOT_PERFORMED,
                   "reason": "review_late_result_pending"}
        return {**record, "rows": rows, "verdict": verdict, "state": review_ledger.STATE_PENDING}

    review_ledger.revise_record(root, record_id, continued)
    ctx._acceptance_pending_review_choice = "finish"
    ctx._completion_selected = {"action": "finish", "answer": answer, "pending_review": "finish",
                                "rationale": "The continued seat answers a detail this answer already states."}
    if receipt == "partial":  # only part of that response reached the author: t2's later answer was never received
        assert rr.result_review_at_delivery(ctx, answer, trace, held.append) is True
        [run] = trace["review_runs"]
        assert "Recorded outcomes not yet shown" in held[1] and "t2-later-answer" in held[1], held
        assert (run["aggregate"], "pending_finish" in run, len(held), len(sends)) == ("PASS", False, 2, 3), run
        assert ctx._acceptance_pending_review_choice == "", "the author chooses after this handback"
        return
    assert rr.result_review_at_delivery(ctx, answer, trace, held.append) is False
    [run] = trace["review_runs"]
    review, cause = _card_cause(trace)
    assert (run["aggregate"], run["pending_finish"], len(held), len(sends)) == ("FAIL", True, 1, 3), run
    assert review["status"] == "fail" and cause == "author_finish_over_fail", review


def test_a_verdict_told_from_a_compact_index_row_leaves_its_unstated_details_unknown(monkeypatch):
    """The record of this answer's review cannot be read now and its compact index row names FAIL without a reason or
    findings. The run that bound the earlier PASS is told the FAIL with those details unknown, never a reason of ""
    and zero findings; a refusal the row records stays."""
    from ouroboros.tools import review_result as rr

    subject = SimpleNamespace(diff_sha="same", tree_sha="bytes")
    passed = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": "same", "tree_sha": "bytes"},
              "rows": [_seat("s1", "out-1")], "verdict": {"aggregate": "PASS", "reason": "pass", "critical_findings": []}}
    indexed = {"record_id": "rec-1", "state": "settled", "subject": passed["subject"], "verdict": {"aggregate": "FAIL"},
               "dispatch_refusal": None}
    rows, records = [[{**indexed, "verdict": {"aggregate": "PASS"}}]], [passed]
    _delivery_reads(monkeypatch, subject, rows, records)
    ctx, trace, held = _reasoned("Deliver."), {}, []

    assert rr.result_review_at_delivery(ctx, "One answer", trace, held.append) is True and ": PASS." in held[0]
    [run] = trace["review_runs"]
    assert (run["critical_count"], run["reason"]) == (0, "pass")
    rows[0], records[0] = [indexed], None  # settled anew; its record unreadable now
    assert rr.result_review_at_delivery(ctx, "One answer", trace, held.append) is True and ": FAIL." in held[1], held
    assert (run["aggregate"], run["critical_count"], run["reason"]) == ("FAIL", None, None), run
    assert rr.result_review_at_delivery(ctx, "One answer", trace, held.append) is False and len(held) == 2
    refused = rr._verdict_facts({**indexed, "verdict": {"aggregate": "NOT_DISPATCHED"},
                                 "dispatch_refusal": {"kind": "review_cycles_exhausted"}})
    assert (refused["dispatch_refusal"], refused["critical_count"], refused["reason"]) == (
        "review_cycles_exhausted", None, None)


# ---------------------------------------- The verdict told last is the one a continued seat's card and a re-read keep

def _told(verdict, *, words="current"):
    """A settled record of this answer (under ``words``) with one answered seat and ``verdict``."""
    return {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": words, "tree_sha": "answer"},
            "rows": [_seat("s1", "out-1")], "verdict": {"aggregate": verdict}}


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
@pytest.mark.parametrize("handback", ["findings", "words_question", "seat_list"])
def test_a_verdict_a_handback_named_before_any_binding_stays_over_a_pending_finish(monkeypatch, verdict, handback):
    """A handback named this wave's settled verdict before any run was bound to it (its findings, or the
    question about changed owner words, which renders no new outcome), then a seat was continued and the author
    finished before it answered. The card keeps the verdict the author was told; a seat list that named no verdict
    leaves the finish before any verdict."""
    from ouroboros.tools import review_result as rr

    monkeypatch.setattr("ouroboros.review_waiting.acknowledge_delivery", lambda *_a, **_k: None)
    ctx, trace, held = _reasoned("The late seat changes nothing asked."), {}, []
    record = _told(verdict)
    if handback == "seat_list":
        assert rr._ready_first(ctx, trace, "rec-1", held.append, record) and verdict not in held[-1]
    else:
        assert rr._show(ctx, held.append, f"[Result review] Your result (record rec-1): {verdict}.", record,
                        handback, outcome=handback == "findings", llm_trace=trace)
    assert not trace.get("review_runs"), "shown before any run is bound"
    continued = {**record, "state": "pending", "verdict": {}, "rows": [_seat("s1", "out-1"), _seat("s2")]}
    assert rr._finish_pending(ctx, trace, "rec-1", SimpleNamespace(diff_sha="current", tree_sha="answer"),
                              continued) is False
    [run] = trace["review_runs"]
    review, _cause = _card_cause(trace)
    if handback == "seat_list":
        assert review["status"] == "awaiting", review
        assert review["author_finish_over"] == {"kind": "before_verdict", "verdict": ""}, review
    elif verdict == "FAIL":
        assert run["aggregate"] == run["aggregate_signal"] == "FAIL" and review["status"] == "fail", review
        assert review["author_finish_over"] == {"kind": "same_answer", "verdict": "FAIL"}, review
    else:
        assert review["status"] == "pass" and "author_finish" not in review, review
        assert review["pending_review"] == {"record_id": "rec-1", "subject_sha": "current"}, review


def test_a_fail_named_by_a_whole_review_status_is_no_receipt_of_its_findings(monkeypatch):
    """Auto, this exact answer: its author's whole ``review_status`` named the settled FAIL and none of its findings. The
    delivery hands those back once, whole, and the author's next delivery is its informed decision over that FAIL;
    nothing is requested."""
    from ouroboros.tools import review_result as rr

    record = _told("FAIL")
    record["verdict"]["critical_findings"] = [{"item": "missing_section", "severity": "critical", "seat_id": "s1",
                                               "reason": "The reply gives two of three findings."}]
    _delivery_reads(monkeypatch, SimpleNamespace(diff_sha="current", tree_sha="answer"), [[record]], [record])
    ctx, held = _reasoned("Deliver.", action="finish", answer="One answer"), []
    trace = {"tool_calls": [{"tool": "review_status", "tool_result_meta": {
        "wave_record_verdict": {"record_id": "rec-1", "verdict": "FAIL"}}}]}
    assert rr._told_last(trace, "rec-1") == "FAIL" and not rr._own_receipts(trace, "rec-1")
    assert rr.result_review_at_delivery(ctx, "One answer", trace, held.append) is True
    assert ": FAIL." in held[0] and "The reply gives two of three findings." in held[0], held
    assert rr.result_review_at_delivery(ctx, "One answer", trace, held.append) is False and len(held) == 1
    [run] = trace["review_runs"]
    assert run["aggregate"] == "FAIL" and run["informed_finish"]["outcomes"] == sorted(rr._outcome_keys(record)), run


@pytest.mark.parametrize("later", ["PASS", "FAIL"])
def test_an_unread_verdict_that_settled_anew_after_its_words_were_asked_is_told_once(monkeypatch, later):
    """The question about changed owner words named this review's PASS; a continued seat then settled the
    same record anew and it cannot be read now. Its words were asked about already, which is no receipt of the new
    verdict: a FAIL is told once (its words not asked again), then bound; an unchanged PASS binds at once."""
    from ouroboros.tools import review_result as rr

    monkeypatch.setattr("ouroboros.review_waiting.acknowledge_delivery", lambda *_a, **_k: None)
    ctx, trace, held = _reasoned("The new words change nothing asked."), {}, []
    record = _told("PASS", words="earlier-words")
    assert rr._show(ctx, held.append, "[Result review] earlier request (record rec-1: PASS)", record,
                    "earlier_request", outcome=False, llm_trace=trace)
    assert rr._shown_verdict(trace, "rec-1") == "PASS" and not rr._own_receipts(trace, "rec-1") - {"rec-1"}
    ctx._result_review_request_asked = [["rec-1", "current-words"]]
    row = {"record_id": "rec-1", "subject": record["subject"], "verdict": {"aggregate": later}}
    subject = SimpleNamespace(diff_sha="current-words", tree_sha="answer")
    if later == "FAIL":
        assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is True
        assert ": FAIL." in held[-1] and "It settled anew since you were told PASS." in held[-1], held[-1]
        assert "do they change what was asked" not in held[-1], "its words were asked about already"
        assert ctx._result_review_request_asked == [["rec-1", "current-words"]]
        assert not trace.get("review_runs") and rr._shown_verdict(trace, "rec-1") == "FAIL"
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is False
    [run] = trace["review_runs"]
    assert len(held) == (2 if later == "FAIL" else 1), held
    assert run["aggregate"] == later and run["earlier_request"] is True


@pytest.mark.parametrize("then", ["deliver", "continue"])
def test_an_unread_fail_told_over_a_bound_pass_is_the_cards_verdict(monkeypatch, then):
    """This answer's PASS was bound to its run; a continued seat settled the same record FAIL, which cannot be
    read now. Its FAIL is told once over that PASS and is from then the run's verdict: the next delivery binds it, and
    a finish beside a seat continued again stays over that FAIL, never over the PASS it replaced."""
    from ouroboros.tools import review_result as rr

    monkeypatch.setattr("ouroboros.review_waiting.acknowledge_delivery", lambda *_a, **_k: None)
    ctx, trace, held = _reasoned("Deliver.", action="finish", answer="FINAL ANSWER: 2"), {}, []
    rr._bind_review_run(trace, _told("PASS"), "current", "advisory")
    row = {"record_id": "rec-1", "subject": {"diff_sha": "current", "tree_sha": "answer"}, "verdict": {"aggregate": "FAIL"}}
    subject = SimpleNamespace(diff_sha="current", tree_sha="answer")
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is True
    assert ": FAIL." in held[0] and "It settled anew since you were told PASS." in held[0], held
    [run] = trace["review_runs"]
    assert run["aggregate"] == run["aggregate_signal"] == "FAIL" and "informed_finish" not in run, run
    if then == "deliver":
        assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is False
        assert len(held) == 1 and run["informed_finish"]["outcome_detail"] == "unread"
    else:
        continued = {**_told("FAIL"), "state": "pending", "verdict": {}, "rows": [_seat("s1", "out-1"), _seat("s2")]}
        assert rr._finish_pending(ctx, trace, "rec-1", subject, continued) is False
    review, _cause = _card_cause(trace)
    assert review["status"] == "fail" and review["author_finish_over"] == {"kind": "same_answer", "verdict": "FAIL"}, review


@pytest.mark.parametrize("index", ["PASS", "FAIL"])
def test_a_verdict_bound_after_an_older_handback_is_the_one_an_unread_record_is_read_against(monkeypatch, index):
    """A handback named this record's FAIL, the seat was continued, and its PASS later reached the author by
    its own tool receipt and was bound. The run holds the verdict told last, so an unread PASS is not told again; a
    FAIL the index names after it is (the handback's older FAIL is no receipt of it)."""
    from ouroboros.tools import review_result as rr

    monkeypatch.setattr("ouroboros.review_waiting.acknowledge_delivery", lambda *_a, **_k: None)
    ctx, trace, held = _reasoned("Deliver.", action="finish", answer="FINAL ANSWER: 2"), {}, []
    assert rr._show(ctx, held.append, "[Result review] Your result (record rec-1): FAIL.", _told("FAIL"), "findings",
                    llm_trace=trace)
    rr._bind_review_run(trace, _told("PASS"), "current", "advisory")
    row = {"record_id": "rec-1", "subject": {"diff_sha": "current", "tree_sha": "answer"}, "verdict": {"aggregate": index}}
    subject = SimpleNamespace(diff_sha="current", tree_sha="answer")
    told = rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2")
    assert told is (index == "FAIL") and len(held) == (2 if index == "FAIL" else 1), held
    if told:
        assert "It settled anew since you were told PASS." in held[-1], held[-1]
        assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is False
    [run] = trace["review_runs"]
    assert run["aggregate"] == index and len(held) == (2 if index == "FAIL" else 1)


def test_an_unread_review_the_index_names_no_verdict_for_is_told_once():
    """With no indexed verdict nothing can match what was told, so its gap is put before the author once (by
    its question pair) and the next delivery binds it, never a hold on every delivery."""
    from ouroboros.tools import review_result as rr

    ctx, trace, held = _reasoned("Deliver.", action="finish", answer="FINAL ANSWER: 2"), {}, []
    row = {"record_id": "rec-1", "subject": {"diff_sha": "current", "tree_sha": "answer"}, "verdict": {}}
    subject = SimpleNamespace(diff_sha="current", tree_sha="answer")
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is True
    assert "formed no verdict: unknown" in held[0] and "settled anew" not in held[0], held
    assert rr._unread_review(ctx, held.append, trace, subject, row, content="FINAL ANSWER: 2") is False
    [run] = trace["review_runs"]
    assert len(held) == 1 and run["aggregate"] == "" and rr._shown_verdict(trace, "rec-1") == ""


def _two_stopped_seats_engine(monkeypatch):
    """Offline Claudexor: of four runs the first two answer clean and the other two stop resumably (account limit); the
    first continuation answers FAIL, the second's POST meets a 404 that proves nothing (#3138), so its seat stays owed.
    Every POST is recorded."""
    import threading

    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    lock, posts, runs, fates = threading.Lock(), [], {}, {}
    fail = {"findings": [{"item": "missing_section", "verdict": "FAIL", "severity": "critical",
                          "reason": "The question asked for three findings; the reply gives two."}]}

    def start(self, request, *, idempotency_key=""):
        with lock:
            self.start_requests.append(dict(request))
            posts.append(dict(request))
            continued = "continueFrom" in request
            if continued and sum(1 for body in posts if "continueFrom" in body) == 2:
                raise ClaudexorUnavailable("predecessor_unknown", "no run owned by this daemon", status_code=404)
            run_id = runs.setdefault(str(idempotency_key), f"run-{len(runs) + 1}")
            if run_id not in fates:
                answered = sum(1 for fate, _model in fates.values() if fate == "pass")
                fates[run_id] = ("fail" if continued else "pass" if answered < 2 else "stop",
                                 str(request.get("model") or "fake-small"))
            return {"runId": run_id, "runDir": "/tmp/fake-run"}

    def detail(self, run_id, **_kw):
        self.run_gets.append(run_id)
        fate, model = fates[run_id]
        if fate == "stop":
            stopped = _terminal_detail("PARTIAL: half of the evidence read", state="failed", model=model)
            stopped["summary"].update(failure={"code": "credential_pool_exhausted", "safeMessage": "Account limit reached"},
                                      resumable={"cause": "pool_exhausted", "carriers": ["native"]})
            return stopped
        return _terminal_detail(json.dumps(fail if fate == "fail" else {"findings": []}), conformance="passed", model=model)

    monkeypatch.setattr(FakeGateway, "start_run", start)
    monkeypatch.setattr(FakeGateway, "get_run", detail)
    monkeypatch.setattr(FakeGateway, "agent_capabilities", lambda self: {
        "harnesses": [dict(FakeGateway.catalog_entry)], "runControlKeys": ["continueFrom"]})
    return posts


def _traced(ctx, trace, tool, handler, *, partial=False, **args):
    """One tool call as the loop records it: the handler's own text, its published result meta and, for an output the
    model saw cut, ``result_partial``."""
    from ouroboros.loop_tool_execution import _typed_result_metadata

    ctx._active_builtin_tool_result = None
    text = handler(ctx, **args)
    meta = _typed_result_metadata(tool, text, False, ctx._active_builtin_tool_result)["tool_result_meta"]
    trace["tool_calls"].append({"tool": tool, "args": dict(args), "tool_result_meta": meta,
                                **({"result_partial": True} if partial else {})})
    return json.JSONDecoder().raw_decode(text, text.index("{"))[0], meta  # a refusal's message precedes its payload


@pytest.mark.parametrize("status_whole", [True, False])
def test_a_fail_first_told_by_a_whole_review_status_is_the_verdict_a_later_finish_goes_over(
        tmp_path, monkeypatch, fake_route, status_whole):
    """Root, Required, one answer, #3418. A wave of four session seats: two answer PASS, two stop; the author is told
    PASS. It continues one stopped seat; that response, which settles the wave FAIL, reached it cut. Its own
    ``review_status`` then names the record's settled FAIL; it continues the other stopped seat (reopened, owed) and
    finishes the same answer. A whole status response told that FAIL, so the card goes over the FAIL; a cut one told
    nothing, so the card keeps the PASS told before. The status names the verdict alone: no ACK, no row's words, no
    POST (six in all, two of them continuations)."""
    from ouroboros.review_state import load_state
    from ouroboros.tools.preflight_review import _handle_review_status
    from ouroboros.tools.review_change import _handle_review_change
    from ouroboros.tools.review_result import result_review_at_delivery

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    set_review_pool(monkeypatch, pool_roster(*(pool_seat(seat, f"fake-review=fake-{seat}", kind="agent_session",
                                                         access="readonly") for seat in ("alpha", "beta", "gamma", "delta"))))
    posts, root, answer = _two_stopped_seats_engine(monkeypatch), review_ledger.ledger_root(ctx), "FINAL ANSWER: 2"
    first = run_review_change(ctx, subject="result", answer=answer)
    record_id, reference, stopped = first["record_id"], first["review_reference"], first["continuable_seats"]
    assert (first["aggregate"], len(posts), len(stopped)) == ("PASS", 4, 2), first
    trace, held = {"tool_calls": []}, []
    assert result_review_at_delivery(ctx, answer, trace, held.append) is True and ": PASS." in held[0], held

    told, _meta = _traced(ctx, trace, "review_change", _handle_review_change, partial=True, review_reference=reference,
                          continue_seats=[{key: stopped[0][key] for key in ("seat_id", "operation_id")}])
    assert (told["state"], told["aggregate"], len(posts)) == ("settled", "FAIL", 5), told
    attempt = [row for row in load_state(root).attempts if row.review_record_id == record_id][-1]
    status, status_meta = _traced(ctx, trace, "review_status", _handle_review_status, partial=not status_whole,
                                  repo_key=attempt.repo_key, tool_name="review_result")
    assert (status["wave_record"]["record_id"], status["wave_record"]["aggregate"]) == (record_id, "FAIL"), status
    assert status_meta["wave_record_verdict"] == {"record_id": record_id, "verdict": "FAIL"}, status_meta
    assert "review_delivery" not in status_meta and len(posts) == 5, "a verdict told, no receipt of words, no POST"

    [other] = told["continuable_seats"]
    owed, _meta = _traced(ctx, trace, "review_change", _handle_review_change, review_reference=reference,
                          continue_seats=[{key: other[key] for key in ("seat_id", "operation_id")}])
    assert (owed["state"], len(posts)) == ("pending", 6), owed
    ctx._acceptance_pending_review_choice = "finish"
    ctx._completion_selected = {"action": "finish", "answer": answer, "pending_review": "finish",
                                "rationale": "The owed seat checks a detail this answer already states."}
    assert result_review_at_delivery(ctx, answer, trace, held.append) is False and len(held) == 1, held

    verdict = "FAIL" if status_whole else "PASS"
    [run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    review, cause = _card_cause(trace)
    assert (run["record_id"], run["aggregate"], run["pending_finish"]) == (record_id, verdict, True), run
    if status_whole:
        assert review["author_finish_over"] == {"kind": "same_answer", "verdict": "FAIL"}, review
        assert cause == "author_finish_over_fail", review
    else:  # a cut status told nothing: the card never names a FAIL its author was not told
        assert (review.get("author_finish_over") or {}).get("verdict") != "FAIL" and cause != "author_finish_over_fail"
    assert len(posts) == 6 and sum(1 for body in posts if "continueFrom" in body) == 2, posts
