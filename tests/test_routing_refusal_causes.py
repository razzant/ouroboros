"""Host-owned cause sentences for refused routing acts (Q3=A; R6/R7/R11/R12/R14).

The receipt line under the owner's message, the host-initiated System row and
the picker's 409 toast all read ONE host table; the browser renders the
sentence verbatim. These pins keep the table complete against every producer
of a refusal reason, keep the phrases factual and short, keep the prefix an
honest statement of the act's outcome, and keep the admission-notice rows in
the chat the owner wrote in.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from ouroboros.project_dialogue import (
    ORIGIN_ADDRESSED_NOTICE_TYPES,
    ROUTING_REFUSAL_CAUSES,
    WORK_SPEECH_ELSEWHERE_TYPES,
    room_membership,
    routing_refusal_cause,
)

REPO = pathlib.Path(__file__).resolve().parents[1]

# Every typed refusal reason that reaches `_emit_routing_receipt`, the promote
# outcome (the host-initiated notice) or the steer receipt — one row each.
REFUSAL_REASONS = (
    # promote / route admission (worker_promotion, events_project_routing,
    # queue.enqueue_task `_admission_blocked`, task_admission.reserve_task_admission)
    "workspace_unusable", "workspace_provisioning_failed", "worker_pool_unavailable",
    "worker_pool_state_unavailable", "duplicate_task_id", "admission_reservation_owned",
    "admission_reservation_lost", "admission_reservation_failed", "admission_fence",
    "admission_rejected", "invalid_admission_reservation", "task_id_lookup_failed",
    "empty_objective", "project_routing_fence", "project_routing_fence_changed", "project_routing_fence_lookup_failed",
    "project_binding_failed", "project_registration_failed", "project_source_error", "note_claim_unrecorded",
    "attachment_admission_rejected", "staging_unavailable",
    "queue_snapshot_persist_unavailable", "queue_snapshot_persist_failed",
    "invalid_skill_repair_constraint", "skill_repair_payload_missing",
    "skill_repair_payload_unreadable", "skill_repair_admission_unwritable",
    "repair_promotion_failed", "task_acceptance_fence", "invalid_task_depth",
    "restart_intake_closed", "restart_admission_unconfirmed", "billing_authority_unavailable",
    "letter_work_starts_no_separate_root",
    # a private start's owner origin (presence_owner_contact.private_start_refusal)
    "private_owner_source_invalid", "private_owner_source_unavailable",
    # the unconfirmed family (handler crash, receipt persistence, routing_wait)
    "promotion_persistence_failed", "routing_receipt_persist_failed",
    "routing_annotation_persist_failed", "source_continuation_publish_failed",
    "confirmation_timeout",
    # steer (supervisor/steering.py)
    "target_unknown", "direct_chat_turn", "subagent_target",
    "cancel_pending", "target_closed", "target_finished", "acceptance_fence_sealed",
    "mailbox_write_failed", "mailbox_write_unconfirmed", "presence_author_closed", "presence_author_elsewhere", "presence_author_unreadable",
    # ensure_project_scope (worker_promotion, events_project_routing)
    "project_scope_conflict", "missing_task_or_project", "ensure_project_scope_failed",
    # the parallel receipt producer (ouroboros/server_owner_routing.py), the owner bot's Reply included
    "project_unavailable", "reply_target_unavailable",
    # a turn that took my human's words and ended without finishing (ouroboros/unanswered_owner_mail.py)
    "turn_ended_unread", "turn_stopped_before_finishing", "turn_ended_before_finishing",
    "turn_finished_without_reply",
    # route_to_project's typed abstention (ouroboros/tools/control_routing.py)
    "target_unspecified", "invalid_project_id", "target_not_found",
)

PRODUCERS = (
    "supervisor/worker_promotion.py",
    "supervisor/events_project_routing.py",
    "supervisor/steering.py",
    "supervisor/queue.py",
    "supervisor/task_admission.py",
    "ouroboros/server_owner_routing.py",
    "ouroboros/tools/control_routing.py",
)
# The scan sees `"reason": "<lit>"` / `reason="<lit>"` only; a code chosen by a
# conditional expression (control_routing.py `failure = ("a" if … else "b")`) is
# invisible to it and is pinned by REFUSAL_REASONS instead.
_REASON_LITERAL = re.compile(r'(?:"reason":\s*|\breason=)"([a-z][a-z0-9_]*)"')

# Literals the producer scan finds that are NOT owner-facing refusal reasons.
EXEMPT = {
    # snapshot-persist / rollback reasons (a persist call's audit label, never a receipt)
    "promote_chat_to_task_rejected", "promote_chat_to_task_failed", "promote_chat_to_task",
    "drain_all_pending", "acceptance_fence_owner_message", "evolve_off", "deep_self_review_enqueued",
    "project_hold_revalidated", "schedule_subagent_admitted",
    "agent_restart_admission", "agent_restart_admission_unconfirmed",
    # the bind-failure events.jsonl row's reason (project_binding_unreadable), never a receipt
    "project_binding_unreadable",
    # success / pseudo reasons on a delivered ensure_project_scope receipt
    "created", "adopted", "attached", "delivered", "renamed", "name_unchanged", "rename_failed",
    # the picker's claim/closing pseudo-reasons (`claimed_option:N` / `answered_option:N`)
    "answered_option", "claimed_option",
    # internal wait/transport outcomes that never reach an owner surface
    "client_message_id_missing", "event_serialization_failed", "handler_returned_no_outcome",
    # StoreBusy's acquisition cause; the same unsent owner retries it off-lock.
    "contention",
}


def test_every_refusal_reason_has_a_short_factual_phrase():
    assert set(REFUSAL_REASONS) == set(ROUTING_REFUSAL_CAUSES)
    for reason, phrase in ROUTING_REFUSAL_CAUSES.items():
        assert phrase == phrase.strip() and len(phrase) <= 60, (reason, phrase)
        assert "_" not in phrase and not phrase.endswith("."), (reason, phrase)
        assert phrase[0].islower() and not phrase.startswith("Not "), (reason, phrase)


@pytest.mark.parametrize(
    "action, status, expected",
    [
        ("promote_chat_to_task", "needs_manual_target", "Not started"),
        ("promote_chat_to_task", "rejected", "Not started"),
        ("steer_task", "needs_manual_target", "Not delivered"),
        ("mailbox_delivery", "unanswered", "Not answered"),
    ],
)
def test_prefix_follows_the_act_and_its_outcome(action, status, expected):
    """The prefix states only what the outcome proves: an UNCONFIRMED act reads
    «Not confirmed» whatever it was; a refused steer «Not delivered»; a refused
    scope bind «Not moved»; every other refused act «Not started»."""
    sentence = routing_refusal_cause(action, status, "project_binding_failed")
    assert sentence == f"{expected}: the project could not be set up"


def test_landed_rows_and_the_picker_carry_no_cause():
    for status in ("scheduled", "delivered", "pending", "dispatch_pending", "accepted"):
        assert routing_refusal_cause("promote_chat_to_task", status, "workspace_unusable") == ""
    # A refusal WITH options is the picker: «Choose a target · A / B» stays.
    assert routing_refusal_cause("route_decision", "needs_manual_target", "target_unspecified",
                                 [{"action": "steer_task", "task_id": "t1"}]) == ""
    # Without options nothing can be chosen, so the row states the cause.
    assert routing_refusal_cause("route_decision", "needs_manual_target", "target_unspecified", []) == (
        "Not started: no destination was chosen"
    )


def test_unknown_reasons_stay_raw_and_unconfirmed_stays_honest():
    """DESIGN sanctions raw over invented: a reason with no row is shown as its
    code (the raw fallback is exempt from the no-underscore rule), while an
    unconfirmed act with an unknown reason reads as the honest uncertainty."""
    assert routing_refusal_cause("promote_chat_to_task", "needs_manual_target", "x_y") == "Not started (x_y)"
    assert routing_refusal_cause("steer_task", "rejected", "x_y") == "Not delivered (x_y)"
    assert routing_refusal_cause("steer_task", "unconfirmed", "x_y") == "Not confirmed: the message may not have arrived"
    assert routing_refusal_cause("promote_chat_to_task", "unconfirmed", "x_y") == (
        "Not confirmed: the task may or may not have started"
    )
    assert routing_refusal_cause("promote_chat_to_task", "needs_manual_target", "") == "Not started"
    assert routing_refusal_cause("promote_chat_to_task", "needs_manual_target", "workspace_unusable") == (
        "Not started: the working folder can't be used"
    )


def test_producer_literals_are_all_covered_or_exempt():
    """Completeness against the code: every `"reason": "<literal>"` /
    `reason="<literal>"` a producer writes has a sentence or an explicit exemption."""
    found = {}
    for relative in PRODUCERS:
        source = (REPO / relative).read_text(encoding="utf-8")
        for match in _REASON_LITERAL.finditer(source):
            found.setdefault(match.group(1), set()).add(relative)
    assert found, "the producer scan found nothing — the regex or the paths drifted"
    missing = {
        literal: sorted(files) for literal, files in found.items()
        if literal not in ROUTING_REFUSAL_CAUSES and literal not in EXEMPT
    }
    assert missing == {}, f"refusal reasons without a host sentence: {missing}"
    assert not (set(EXEMPT) & set(ROUTING_REFUSAL_CAUSES)), "a reason cannot be both exempt and worded"


def test_origin_addressed_notice_types_cover_admission_and_steering():
    assert ORIGIN_ADDRESSED_NOTICE_TYPES == frozenset({
        "task_not_started", "task_start_unconfirmed", "steer_not_delivered", "relay_reply",
    })


def test_origin_addressed_notice_rows_stay_in_the_owners_chat(subtests):
    """R12: the refused task id is bound to the project it never started in, so
    binding lineage would move the notice out of Main into that project on
    reload. The notice is addressed to the chat the OWNER wrote in. A relay's answer
    is its work's speech too: it stays in that chat and also joins its work's Project."""
    for notice_type in sorted(ORIGIN_ADDRESSED_NOTICE_TYPES):
        with subtests.test(notice_type=notice_type):
            rooms = lambda task_id, parent="", root="": 77 if "refused-task" in (task_id, parent, root) else 0  # noqa: E731
            main = room_membership(1, {77}, [], rooms)
            project = room_membership(77, {77}, [], rooms)
            notice = {"direction": "system", "type": notice_type, "task_id": "refused-task", "chat_id": 1}

            assert main(1, notice) is True
            assert project(1, notice) is (notice_type in WORK_SPEECH_ELSEWHERE_TYPES)
            assert project(77, {**notice, "chat_id": 77}) is True
            # An ordinary bound row keeps today's behaviour: lineage moves it to its room.
            ordinary = {"direction": "out", "type": "chat", "task_id": "refused-task", "chat_id": 1}
            assert main(1, ordinary) is False
            assert project(1, ordinary) is True


@pytest.mark.parametrize(("after_lock", "labelled", "chat_id"), [
    (False, False, -1001),
    (True, True, 1),
    (True, True, 0),
])
def test_cancel_refusal_is_one_system_notice_only_when_no_owner_receipt_can_tell_it(
    tmp_path, monkeypatch, chat_id, labelled, after_lock,
):
    import types
    import ouroboros.cancel_intents as cancel_intents
    from ouroboros.owner_mailbox import drain_owner_entries
    from supervisor.steering import _handle_steer_task

    checks = iter([False, True] if after_lock else [True])
    monkeypatch.setattr(cancel_intents, "cancel_pending", lambda *_a, **_k: next(checks))
    notices = []
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path, PENDING=[],
        RUNNING={"target": {"task": {"id": "target", "title": "Review", "chat_id": chat_id,
                                    "drive_root": str(tmp_path)}}},
        send_with_budget=lambda cid, text, **kw: notices.append((cid, text, kw)),
    )
    _handle_steer_task({
        "target_task_id": "target", "message": "Continue", "chat_id": chat_id,
        "client_message_id": "owner-message" if labelled else "agent-steer:unlabelled",
        "issuer": {"kind": "owner_turn"},
    }, ctx)

    assert drain_owner_entries(tmp_path, "target") == []
    if chat_id < 0:
        assert notices == []
    else:
        # No bridge handed the ACK over, so no owner receipt can tell it, labelled or not: this row is the
        # notice's carrier, answering no owner row (the host accepted none under "owner-message" here).
        cause = routing_refusal_cause("steer_task", "rejected", "cancel_pending")
        assert notices == [(chat_id, "Review · " + cause, {
            "role": "system", "system_type": "steer_not_delivered", "task_id": "target",
            "progress_meta": {
                "routing_notice_carrier": "system", "reply_to": {},
                "notice": {"code": "routing_refusal", "template": "{title} · " + cause,
                           "values": {"title": "Review"}},
            },
        })]


def test_the_parallel_receipt_producer_reads_the_same_host_table(tmp_path):
    """`server_owner_routing._record_routing_receipt` is the SECOND producer of a
    routing receipt. Its one refusal — an owner message addressed to a reserved
    project that is no longer available — used to leave the owner line to a
    hardcoded browser label; it now carries the host sentence on the durable row
    and on the live ack. A landed receipt still carries none."""
    import types

    from ouroboros.project_dialogue import latest_chat_annotations
    from ouroboros.server_owner_routing import _record_routing_receipt

    acks = []
    bridge = types.SimpleNamespace(send_routing_ack=lambda chat_id, **kw: acks.append((chat_id, kw)))
    ctx = types.SimpleNamespace(DRIVE_ROOT=tmp_path)

    _record_routing_receipt(
        bridge, ctx, chat_id=1, client_message_id="owner-pu",
        action="project_route", target="gone", status="project_unavailable",
        reason="project_unavailable",
    )
    row = latest_chat_annotations(tmp_path)["owner-pu"]
    assert (row["status"], row["reason"]) == ("project_unavailable", "project_unavailable")
    assert row["cause"] == "Not started: the project is no longer available"
    assert acks[0][1]["cause"] == row["cause"]

    _record_routing_receipt(
        bridge, ctx, chat_id=1, client_message_id="owner-ok",
        action="mailbox_delivery", target="t-1", status="delivered",
    )
    assert "cause" not in latest_chat_annotations(tmp_path)["owner-ok"]
    assert "cause" not in acks[1][1]


def test_unconfirmed_mailbox_write_tells_the_message_not_the_task_start(tmp_path):
    """An addressed Reply whose mailbox write could not be verified (`server_owner_routing._route_owner_message`)
    is neither saved nor refused: the host's own receipt says the MESSAGE may not have arrived, never that a task
    may or may not have started, on the durable annotation and on the live ack alike."""
    import types

    from ouroboros.project_dialogue import latest_chat_annotations
    from ouroboros.server_owner_routing import _record_routing_receipt

    acks = []
    bridge = types.SimpleNamespace(send_routing_ack=lambda chat_id, **kw: acks.append((chat_id, kw)))
    ctx = types.SimpleNamespace(DRIVE_ROOT=tmp_path)
    _record_routing_receipt(
        bridge, ctx, chat_id=1, client_message_id="owner-reply",
        action="mailbox_delivery", target="work-1", status="unconfirmed", reason="mailbox_write_unconfirmed",
    )
    sentence = "Not confirmed: the message may not have reached the task"
    assert latest_chat_annotations(tmp_path)["owner-reply"]["cause"] == sentence
    assert acks[0][1]["cause"] == sentence
    assert "start" not in sentence


# --- What a reader of a refused start is told (``promotion_intent.start_notice``) ---


def _refused_start(status="rejected", *, admission=None, **intent):
    return {
        "task_id": "start-1", "status": "failed", "reason_code": "worker_pool_unavailable",
        "result": "Promotion was not scheduled: worker_pool_unavailable. maintenance",
        "promotion_intent": {"objective": "Draw the east case.", "title": "East case", "project_id": "moth-hall", **intent},
        "promotion_admission": {"status": status, "reason": "worker_pool_unavailable",
                                "worker_pool_disabled_reason": "maintenance", "detail": "", **(admission or {})},
    }


def _every_short_reader(row):
    import json

    from ouroboros.tools.control_task_results import _compact_child_projection
    from ouroboros.tools.task_result_views import render_result_view

    for view in ("answer", "summary", "evidence"):
        text = render_result_view(row, task_id="start-1", view=view, known_result_sha256="", child_result_sha256="0" * 64,
                                  disclosures={}, outcome_summary="{}")
        yield view, json.loads(text).get("start_notice", "")
    yield "wait", _compact_child_projection("start-1", row, "").get("start_notice", "")


@pytest.mark.parametrize("status", ["rejected", "not_started"])
def test_the_compact_wait_of_a_refused_start_names_its_cause_and_where_its_call_is(status):
    """The routing wait's own projection: the one short reader the rendered views do not carry."""
    from ouroboros.tools.control_task_results import _compact_child_projection

    said = _compact_child_projection("start-1", _refused_start(status), "").get("start_notice", "")
    assert f"Task start-1: {status}. Cause: {ROUTING_REFUSAL_CAUSES['worker_pool_unavailable']}: maintenance." in said
    assert "An explicit retry is available: get_task_result('start-1')" in said
    assert "Draw the east case." not in said, "a short view copies no assignment"


@pytest.mark.parametrize("status", ["rejected", "not_started"])
def test_a_start_that_named_the_repository_itself_prints_no_corrupted_call(status):
    """Admission normalized its exact workspace_root to the ``none`` sentinel (#1315): the saved call cannot name
    the repository again, so the notice asks for the exact path instead of printing a folder-less-task call."""
    from ouroboros.promotion_intent import start_notice

    row = _refused_start(status, admission={"phase": "admitting"} if status == "not_started" else None,
                         workspace="none", workspace_root="", resource_intent={"kind": "system_repo"})
    for compact in (False, True):
        notice = start_notice("start-1", row, compact=compact)
        assert "start_task(" not in notice, notice
        assert "Send the exact repository path again as workspace_root" in notice, notice
        assert "authority_fields=['promotion_intent']" in notice, notice
        assert "Nothing restarts automatically." in notice, notice
        assert '"workspace"' not in notice, "no call fragment is printed"


def test_a_start_that_landed_has_no_notice():
    row = {**_refused_start("scheduled"), "status": "completed"}
    assert {said for _reader, said in _every_short_reader(row)} == {""}


@pytest.mark.parametrize("mine", [True, False])
def test_a_refused_start_of_my_own_work_says_what_it_may_do_instead(mine):
    from ouroboros.promotion_intent import start_notice
    from ouroboros.tools.control_routing import MINE_WAY_FORWARD

    row = _refused_start("not_started", own_declared=mine, admission={"reason": "consciousness_off"})
    assert (MINE_WAY_FORWARD.rstrip(".") in start_notice("start-1", row)) is mine


CLAIM = {"topic": "harbour", "expected_revision": "r1"}


@pytest.mark.parametrize("status", ["rejected", "not_started"])
@pytest.mark.parametrize("intent, said", [
    ({"host_initiated": True, "title": ""}, "they choose again there"),
    ({"claim_note": CLAIM}, "send its current revision"),
    ({"source": "https://example.invalid/cases.git"}, "send the source again"),
])
def test_a_start_whose_call_cannot_be_repeated_prints_none(status, intent, said):
    from ouroboros.promotion_intent import start_notice

    row = _refused_start(status, admission={"phase": "admitting"} if status == "not_started" else None, **intent)
    for compact in (False, True):
        notice = start_notice("start-1", row, compact=compact)
        assert said in notice and "start_task(" not in notice and "Nothing restarts automatically." in notice, notice


def _retry_arguments(notice):
    import json

    assert "explicit retry" in notice.lower() and "nothing restarts automatically" in notice.lower()
    args = notice.partition("start_task(")[2].lstrip()
    call, end = json.JSONDecoder().raw_decode(args)
    assert args[end:].lstrip().startswith(")") and "start_task(" not in args[end:]
    return call


@pytest.mark.parametrize("intent", [{"claim_note": CLAIM}, {"source": "https://example.invalid/cases.git"}])
def test_a_start_nobody_took_up_keeps_its_ready_call(intent):
    from ouroboros.promotion_intent import start_notice

    notice = start_notice("start-1", _refused_start("not_started", admission={"phase": "prepared"}, **intent))
    call = _retry_arguments(notice)
    assert intent.items() <= call.items()


def test_a_retry_in_another_turn_needs_the_original_message_and_files():
    from ouroboros.promotion_intent import start_notice

    assert "owner_source" not in start_notice("start-1", _refused_start("rejected"))
    row = _refused_start("rejected", client_message_id="owner-words",
                         attachment_uploads=[{"path": "/plan.txt", "label": "plan.txt"}])
    notice = start_notice("start-1", row)
    assert "start_task(" in notice and '"client_message_id"' not in notice, notice  # the call carries no source of its own
    assert "original message and files" in notice and "authority_fields=['promotion_intent']" in notice and "owner_source" in notice


def test_a_start_never_admitted_is_not_offered_continue_while_an_interrupted_work_is():
    from ouroboros.owner_continue import continuation_eligibility

    row = {"task_id": "start-1", "status": "failed", "reason_code": "worker_pool_unavailable"}
    assert continuation_eligibility(row, "start-1")["eligible"] is True
    refused = continuation_eligibility({**row, "admission_outcome": "never_admitted"}, "start-1")
    assert refused == {"eligible": False, "cause": "worker_pool_unavailable", "refusal": "never_admitted"}


def test_the_letter_of_a_start_a_restart_withdrew_claims_nothing_about_its_save(tmp_path):
    from ouroboros.promotion_intent import start_letter

    intent = {"task_id": "start-1", "title": "East case", "objective_author": {"kind": "task", "task_id": "teller"}}
    letter = start_letter(tmp_path, intent, "restart_admission_unconfirmed", unknown="its admission could not be confirmed")
    assert "restart_admission_unconfirmed" in letter and "saved copy" in letter and "may still start" in letter
    assert ROUTING_REFUSAL_CAUSES["restart_admission_unconfirmed"] not in letter
    assert "check" in letter.lower() and "before you start" in letter
    assert "get_task_result('start-1')" in letter and "start_task(" not in letter


def test_the_receipt_line_of_a_refused_start_promises_no_ready_call():
    from ouroboros.routing_wait import routing_act_lines

    [line] = routing_act_lines([{"action": "promote_chat_to_task", "target": "start-1", "status": "not_started",
                                 "retry_available": True}])
    assert "start-1" in line and "not_started" in line and "get_task_result" in line
    assert "ask again" in line and "start_task" not in line


@pytest.mark.parametrize("action", ["promote_chat_to_task", "route_to_project"])
def test_another_turn_sees_queue_proof_separately_from_the_unconfirmed_message(tmp_path, action):
    from ouroboros.chat_annotations import append_chat_annotation, chat_annotation_receipt
    from ouroboros.promotion_intent import scheduled_receipt
    from ouroboros.routing_wait import message_routing_acts, routing_act_lines, wait_for_promotion_admission
    from ouroboros.task_results import write_task_result

    source = (1, "owner-message", "owner-row")
    event = {"task_id": "start-1", "routing_token": "act", "client_message_id": source[1]}
    assert append_chat_annotation(tmp_path, source[1], action=action, target="start-1", routing_token="act",
                                  status="unconfirmed", source_chat_id=source[0], source_row_address=source[2])
    [pending] = message_routing_acts(tmp_path, [source])
    assert pending["status"] == "unconfirmed"
    write_task_result(tmp_path, "start-1", "scheduled", **scheduled_receipt(event, event, "failed"))
    receipt = wait_for_promotion_admission(tmp_path, "start-1", "act", timeout_sec=0)
    assert receipt["status"] == "unconfirmed" and receipt["queue_snapshot_persisted"] is True
    [act] = message_routing_acts(tmp_path, [source])
    assert (act["target"], act["status"], act["routing_receipt_status"]) == ("start-1", "scheduled", "failed")
    [line] = routing_act_lines([act])
    assert "scheduled" in line and "receipt unconfirmed" in line and "ask again" not in line
    assert chat_annotation_receipt(tmp_path, source[1], "act")["status"] == "unconfirmed"
    assert append_chat_annotation(tmp_path, source[1], action=action, target="start-1", routing_token="other",
                                  status="unconfirmed", source_chat_id=source[0], source_row_address=source[2])
    assert [row["status"] for row in message_routing_acts(tmp_path, [source])] == ["scheduled", "unconfirmed"]


def _stored_start(tmp_path, status):
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolContext

    row = _refused_start(status, admission={"phase": "prepared"} if status == "not_started" else None)
    write_task_result(tmp_path, row.pop("task_id"), row.pop("status"), **row)
    return ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="teller")


@pytest.mark.parametrize("view", ["answer", "summary", "evidence"])
@pytest.mark.parametrize("status", ["not_started", "rejected"])
def test_a_short_read_of_a_refused_start_copies_no_assignment(tmp_path, status, view):
    """The public reader: a start that never began has the notice as its whole answer, a rejected one keeps its result."""
    import json

    from ouroboros.tools.control_task_results import _get_task_result

    ctx = _stored_start(tmp_path, status)
    short = _get_task_result(ctx, "start-1", view=view)
    said = short if status == "not_started" else json.loads(short)["start_notice"]
    assert "start-1" in said and status in said and ROUTING_REFUSAL_CAUSES["worker_pool_unavailable"] in said
    assert "get_task_result('start-1')" in said and "whole" in said and "start_task" in said and "explicit retry" in said
    assert "start_task(" not in said and "Draw the east case." not in short


@pytest.mark.parametrize("status", ["not_started", "rejected"])
def test_a_whole_read_of_a_refused_start_prints_one_repeatable_call(tmp_path, status):
    """One case per status: the reads every parameter already proved, with the printed call verified by the arguments
    it carries, not by the formatting of its text."""
    from ouroboros.tools.control_task_results import _get_task_result

    ctx = _stored_start(tmp_path, status)
    for whole in (_get_task_result(ctx, "start-1"), _get_task_result(ctx, "start-1", view="full")):
        call = _retry_arguments(whole)
        assert (call["objective"], call["title"], call["project_id"]) == (
            "Draw the east case.", "East case", "moth-hall"), whole
    kept = _get_task_result(ctx, "start-1", authority_fields=["promotion_intent"])
    assert '"objective": "Draw the east case."' in kept and "Cause:" not in kept, "exact fields are read as they stand"


@pytest.mark.parametrize("status", ["not_started", "rejected"])
def test_a_scoped_read_of_a_refused_start_names_its_reread_with_that_scope(tmp_path, monkeypatch, status):
    from ouroboros import presence_authority
    from ouroboros.promotion_intent import start_notice
    from ouroboros.tools.control_task_results import _get_task_result

    monkeypatch.setattr(presence_authority, "presence_caller_binding", lambda *_a, **_k: "place")
    for judge in ("presence_work_refusal", "presence_effective_refusal"):
        monkeypatch.setattr(presence_authority, judge, lambda *_a, **_k: "")
    read = _get_task_result(_stored_start(tmp_path, status), "start-1", view="summary", presence_scope="own_binding")
    assert "get_task_result('start-1', presence_scope='own_binding') prints its whole start_task call" in read, read
    chosen = start_notice("start-1", _refused_start(source="https://example.invalid/cases.git"), scope="own_binding")
    assert "authority_fields=['promotion_intent'], presence_scope='own_binding' reads the saved assignment" in chosen
