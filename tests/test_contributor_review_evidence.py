"""Receipt-honesty regressions for the contributor review lane."""

import hashlib
import pathlib

import pytest


def test_packet_path_fields_are_posix_under_their_placeholders_on_every_os(monkeypatch):
    """A Windows run writes the packet a POSIX run writes: a path field under a
    replaced root reads ``$REVIEW_DRIVE/observability/...``, while free text keeps
    its own characters (a transcript's ``\\d`` is not a separator)."""
    from scripts import contributor_review_evidence as evidence

    win = pathlib.PureWindowsPath
    drive, repo, home = win("D:/a/_temp/drive"), win("D:/a/ouroboros"), win("C:/Users/runneradmin")
    replacements = sorted([(str(drive), "$REVIEW_DRIVE"), (str(repo), "$REPO"), (str(home), "$HOME")],
                          key=lambda item: len(item[0]), reverse=True)
    monkeypatch.setattr(evidence, "_NATIVE_SEPARATORS", ("\\", "/"), raising=False)
    packet = evidence.public_projection({
        "prompt_ref": {"manifest_ref": {"path": str(drive / "observability" / "calls" / "review" / "t1_prompt.json")}},
        "review_record": {"path": str(drive / "state" / "r1.json"), "subject": {"root": str(repo)}},
        "review_data_root": str(drive),
        "transcript": f"read {repo / 'README.md'}\nmatch \\d+ then {drive}",
    }, replacements=replacements)
    assert packet == {
        "prompt_ref": {"manifest_ref": {"path": "$REVIEW_DRIVE/observability/calls/review/t1_prompt.json"}},
        "review_record": {"path": "$REVIEW_DRIVE/state/r1.json", "subject": {"root": "$REPO"}},
        "review_data_root": "$REVIEW_DRIVE",
        "transcript": "read $REPO\\README.md\nmatch \\d+ then $REVIEW_DRIVE",
    }

    monkeypatch.setattr(evidence, "_NATIVE_SEPARATORS", ("/",), raising=False)
    assert evidence.public_projection(
        {"path": "/tmp/drive/odd\\name.json", "root": "/tmp/drive"},
        replacements=[("/tmp/drive", "$REVIEW_DRIVE")],
    ) == {"path": "$REVIEW_DRIVE/odd\\name.json", "root": "$REVIEW_DRIVE"}


def test_receipt_mismatch_keeps_the_original_block_cause_as_the_headline():
    """#1568: a stop leaves seats without receipts; that symptom rides beside the cause."""
    from scripts.contributor_review_evidence import finalize_contributor_outcome

    exit_code, outcome = finalize_contributor_outcome(
        outcome={
            "status": "blocked",
            "block_reason": "tests_preflight_blocked",
            "message": "Focused preflight failed: test_example.py::test_case",
        },
        exit_code=3,
        mismatches=["response_receipt_absent:triad:slot_1"],
    )

    assert exit_code == 3
    assert outcome["block_reason"] == "tests_preflight_blocked"
    assert outcome["message"] == (
        "Focused preflight failed: test_example.py::test_case 1 execution-receipt mismatch(es) "
        "are recorded beside this result (execution_receipt_mismatches)."
    )
    assert outcome["execution_receipt_mismatches"] == ["response_receipt_absent:triad:slot_1"]
    assert "original_block_reason" not in outcome


def test_a_genuine_block_beside_receipt_drift_stays_a_reviewer_verdict():
    from scripts.contributor_review_evidence import EXIT_CLASS, contributor_result, finalize_contributor_outcome

    finding = {"severity": "critical", "item": "cross_module_bugs", "text": "real defect"}
    exit_code, outcome = finalize_contributor_outcome(
        outcome={"status": "blocked", "block_reason": "critical_findings",
                 "message": "Reviewers found a critical defect.", "combined_findings": [finding]},
        exit_code=1,
        mismatches=["model_absent:pool:s2", "custody_unproven:pool:s3"],
    )
    assert (exit_code, contributor_result(exit_code), EXIT_CLASS[exit_code]) == (1, "BLOCKED", "genuine_review_block")
    assert outcome["block_reason"] == "critical_findings" and outcome["combined_findings"] == [finding]
    assert outcome["execution_receipt_mismatches"] == ["model_absent:pool:s2", "custody_unproven:pool:s3"]


def test_a_late_result_block_keeps_its_same_commit_instruction():
    from scripts.contributor_review_evidence import contributor_result, finalize_contributor_outcome

    instruction = ("⚠️ REVIEW_PENDING: physical reviewer work remains in flight. Retry the same commit to "
                   "reconcile that exact paid wave; no second dispatch is allowed.")
    exit_code, outcome = finalize_contributor_outcome(
        outcome={"status": "blocked", "block_reason": "review_late_result_pending", "message": instruction},
        exit_code=3,
        mismatches=[f"session_settlement_unproven:pool:s{i}" for i in range(4)],
    )
    assert (exit_code, contributor_result(exit_code)) == (3, "INCOMPLETE")
    assert outcome["block_reason"] == "review_late_result_pending"
    assert outcome["message"].startswith(instruction) and "4 execution-receipt mismatch(es)" in outcome["message"]


@pytest.mark.parametrize("outcome", ["", "removed", "gone_after_unknown", "kept"])
def test_shared_project_receipts_bind_final_retirement_after_all_slots_settle(tmp_path, outcome):
    from ouroboros import delegate_custody as custody
    from ouroboros.observability import persist_call
    from scripts.contributor_review_evidence import bind_execution_receipts

    config = {
        "pool_slots": [{
            "slot_id": slot_id,
            "route": {
                "kind": "agent_session",
                "target_id": "codex=gpt-5.6-sol",
                "profile_id": "pinned",
            },
            "effort": "high",
        } for slot_id in ("slot_1", "slot_2")],
    }
    actors = []
    for index, slot_id in enumerate(("slot_1", "slot_2"), start=1):
        run_id = f"run-{index}"
        prompt_ref = persist_call(
            tmp_path, task_id="review", call_id=f"prompt-{index}", call_type="prompt",
            payload={"slot": {
                "slot_id": slot_id, "model": "codex=gpt-5.6-sol",
                "effort": "high", "route": "agent_session",
                "session_target": "codex=gpt-5.6-sol",
                "session_profile": "pinned",
            }},
        )
        transcript = f"review {index} complete"
        response_ref = persist_call(
            tmp_path, task_id="review", call_id=f"response-{index}",
            call_type="response", payload={
                "message": {"session_transcript": transcript},
                "usage": {
                    "provider": "claudexor", "delegated_route": "codex",
                    "resolved_model": "gpt-5.6-sol", "applied_profile": "pinned",
                    "applied_access": "readonly", "custody_durable": True,
                    "delegated_run_id": run_id,
                    "settlement": {
                        "settled": True, "ledger_recorded": True,
                        "project_retired": False,
                    },
                    "verdict_provenance": {
                        "raw_transcript_chars": len(transcript),
                        "raw_transcript_sha256": hashlib.sha256(
                            transcript.encode()
                        ).hexdigest(),
                    },
                },
            },
        )
        actors.append(("pool", {
            "slot_id": slot_id, "status": "responded",
            "prompt_ref": prompt_ref, "response_ref": response_ref,
        }))
        custody.record_started(tmp_path, custody.RunCustody(
            run_id=run_id, task_id="review", project_id="shared-project",
            project_owned=True, ledger_root=str(tmp_path),
        ))

    for index in (1, 2):
        custody.emit(tmp_path, custody.LEDGER_RECORDED, {"run_id": f"run-{index}"})
        custody.emit(tmp_path, custody.SETTLED, {"run_id": f"run-{index}"})
    facts = {"project_kept": True} if outcome == "kept" else {"removal_outcome": outcome} if outcome else {}
    custody.emit(tmp_path, custody.PROJECT_RETIRED, {"run_id": "run-1", **facts})
    custody._CUSTODY.clear()

    receipts, mismatches, _ = bind_execution_receipts(
        actors=actors, resolved_config=config, drive_root=tmp_path,
    )

    assert mismatches == []
    for row in receipts:
        settlement = row["observed"]["settlement"]
        assert settlement["registration_discharged"] is True
        assert settlement["project_retired"] is (outcome in ("", "removed"))
        assert settlement.get("removal_outcome", "") == outcome
    assert all(
        row["observed"]["settlement"]["bound_at"]
        == "panel_complete_custody_replay"
        for row in receipts
    )


@pytest.mark.parametrize("catalog", ["free", "held"])
def test_a_packed_reviews_receipts_are_read_from_its_own_packs(tmp_path, catalog):
    """A finished review's seat receipts may lie only in its own evidence pack. Binding names the review's task, so
    its own sidecars answer them whether or not the shared packs catalog can: no receipt reads as unreadable."""
    import threading

    from ouroboros import evidence_packs, store
    from ouroboros.observability import persist_call
    from scripts.contributor_review_evidence import bind_execution_receipts

    config = {"pool_slots": [{"slot_id": "slot_1", "route": {"kind": "api_chat", "target_id": "model-a"}}]}
    prompt_ref = persist_call(tmp_path, task_id="review", call_id="prompt-1", call_type="prompt",
                              payload={"slot": {"slot_id": "slot_1", "model": "model-a", "route": "api_chat"}})
    response_ref = persist_call(tmp_path, task_id="review", call_id="response-1", call_type="response",
                                payload={"message": {"content": "verdict"},
                                         "usage": {"provider": "openrouter", "resolved_model": "model-a"}})
    actors = [("pool", {"slot_id": "slot_1", "status": "responded",
                        "prompt_ref": prompt_ref, "response_ref": response_ref})]
    members = evidence_packs.loose_members(tmp_path, "review")
    pack, sidecar = evidence_packs.write_pack(tmp_path, "review", 1, members)
    evidence_packs.ensure_index(tmp_path)  # the pass's one rebuild, before its writer (``index_upsert``)
    evidence_packs.index_upsert(tmp_path, pack, sidecar)
    for member in members:
        member["source"].unlink()
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.name_lock(tmp_path, evidence_packs.INDEX_LOCK_NAME, timeout_sec=5):
            held.set()
            release.wait(600)

    holder = threading.Thread(target=hold, name="packer-holds-index")
    if catalog == "held":
        holder.start()
        assert held.wait(5)
    try:
        with store.acquisition_budget(0):
            receipts, mismatches, _ = bind_execution_receipts(
                actors=actors, resolved_config=config, drive_root=tmp_path, task_id="review")
    finally:
        release.set()
        if catalog == "held":
            holder.join(10)
    assert not [item for item in mismatches if item.startswith("unreadable_")], mismatches
    # Both receipts were read from the pack: the prompt's slot names the sent model, and the response's usage names
    # the target the reply was bound and priced under. Which model answered is the reply's own claim
    # (``observed.model``), and this reply names none.
    assert receipts[0]["dispatched"]["model"] == "model-a" and receipts[0]["api_response_target"] == "model-a"
