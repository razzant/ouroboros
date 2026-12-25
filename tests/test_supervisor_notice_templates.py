"""Supervisor receipts leave data in slots and retain their pre-localization English."""
from types import SimpleNamespace

from ouroboros.host_notice import is_coalescible_machine_notice
from supervisor import events_runtime_controls, worker_chat_lane
from supervisor.events_project_routing import routing_refusal_notice
from supervisor.events_subagent_admission import _scheduled_notice
from supervisor.evolution_lifecycle import evolution_stop_notices
from supervisor.queue_transitions import evolution_stop_report


def test_routing_receipt_never_offers_title_or_unknown_reason_as_translation_source():
    title, reason = "Private title {for_us}", "unregistered {incident:17}"
    text, said = routing_refusal_notice("steer_task", "rejected", reason, title)
    assert text == f"{title} · Not delivered ({reason})"
    assert said["notice"]["template"] == "{title} · Not delivered ({reason})"
    assert said["notice"]["values"] == {"title": title, "reason": reason}
    text, said = routing_refusal_notice("steer_task", "unconfirmed", reason, title)
    assert text == f"{title} · Not confirmed: the task may or may not have started"
    assert said["notice"]["values"] == {"title": title}


def test_scheduled_child_words_and_cap_are_literal_values():
    text, said = _scheduled_notice("kid", "Analyse {my manuscript}", "research {draft}", True, True, 3)
    assert text == ("🗓️ Scheduled subagent kid (research {draft}): Analyse {my manuscript} "
                    "(queued behind active subagent cap 3; it will start when a slot frees)")
    notice = said["notice"]
    assert notice["template"].format_map(notice["values"]) == text.removeprefix("🗓️ ")
    assert notice["values"] == {"task_id": "kid", "objective": "Analyse {my manuscript}", "role": "research {draft}", "cap": "3"}
    text, _ = _scheduled_notice("root", "Analyse {my manuscript}", "", False, True, None)
    assert text == "🗓️ Scheduled task root: Analyse {my manuscript}"


def test_evolution_stop_receipt_preserves_mixed_outcomes_and_old_english():
    facts = {"cancelled": ["c"], "already_settled": ["a"], "not_found": ["n"],
             "failed": ["f"], "intent_write_failed": ["i"]}
    rows, incomplete = evolution_stop_notices(facts)
    before, was_incomplete = evolution_stop_report(facts)
    assert incomplete and was_incomplete
    assert [text for text, _ in rows] == before == [
        "🛑 Stopped evolution task(s): c",
        "ℹ️ Already settled (nothing left to cancel): a, n",
        "⚠️ Evolution stop INCOMPLETE — still live: f, i. These tasks were kept (cancellation could not be made "
        "durable or the teardown failed); retry the stop or cancel them individually.",
    ]
    assert [said["notice"]["values"] for _, said in rows] == [
        {"task_ids": "c"}, {"task_ids": "a, n"}, {"task_ids": "f, i"}]
    assert all(not is_coalescible_machine_notice({"type": "evolution_notice", "text": text, **said}, {"kind": "host"})
               for text, said in rows)


def test_restart_intake_carries_the_original_link_and_the_new_notice():
    text, kwargs = worker_chat_lane._restart_intake_refusal({"client_message_id": "send123"})
    assert text == "Restart intake is closed. This turn was not accepted; send it after Restart."
    assert kwargs["progress_meta"]["notice"]["template"] == text
    assert kwargs["progress_meta"]["client_message_id"] == "send123"


def test_promotion_diagnostics_are_values_not_translation_keys(monkeypatch):
    reason = 'unrecognized reason {27}'
    monkeypatch.setattr('ouroboros.deployment_policy.body_replacement_refusal', lambda: reason)
    sends = []
    ctx = SimpleNamespace(load_state=lambda: {'owner_chat_id': 42},
                          send_with_budget=lambda *args, **kwargs: sends.append((args, kwargs)))
    events_runtime_controls._handle_promote_to_stable({}, ctx)
    ((chat, raw), kwargs), = sends
    assert chat == 42 and raw == f'❌ Promotion to stable refused: {reason}'
    notice = kwargs['progress_meta']['notice']
    assert notice['template'] == 'Promotion to stable refused: {reason}'
    assert notice['values'] == {'reason': reason} and 'terms' not in notice


def test_light_mode_evolution_toggle_delivers_the_same_refusal_with_presentation(monkeypatch):
    monkeypatch.setattr("ouroboros.config.get_runtime_mode", lambda: "light")
    sends = []
    ctx = SimpleNamespace(load_state=lambda: {"owner_chat_id": 42},
                          send_with_budget=lambda *args, **kwargs: sends.append((args, kwargs)))
    events_runtime_controls._handle_toggle_evolution({"enabled": True, "source": "owner_chat"}, ctx)
    ((chat, raw), kwargs), = sends
    assert chat == 42 and kwargs["role"] == "system" and kwargs["system_type"] == "evolution_notice"
    notice = kwargs["progress_meta"]["notice"]
    assert raw == f"🧬 {notice['template']}" and notice["values"] == {}
